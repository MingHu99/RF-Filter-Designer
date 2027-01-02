"""Planar / SIW Auto-ASM variable planning and payload geometry helpers."""

from __future__ import annotations

import copy
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


PLANAR_SIW_KINDS = frozenset(
    {
        "siw_cavity",
        "waveguide_iris",
        "microstrip_coupled_line",
        "microstrip_hairpin",
        "microstrip_open_loop",
        "microstrip_interdigital",
        "microstrip_stub_lc",
        "microstrip_stepped_lpf",
        "microstrip_radial_stub",
        "microstrip_spiral_lc",
    }
)


@dataclass(frozen=True)
class PlanarAsmVarSpec:
    """One tunable physical PCB / SIW geometric parameter in millimetres."""

    name: str
    kind: str  # cav_dim | iris_w | cross_iris_w | io_iris_w | probe_inset | cross_slot | res_len | gap | tap_offset | cross_gap | sec_len
    indices: tuple[int, ...]
    init_val: float
    lo: float
    hi: float
    max_step: float
    cm_pairs: tuple[tuple[int, int], ...] = ()
    expected_sign: float = 1.0


@dataclass
class PlanarAsmIterRecord:
    iteration: int
    stage: str
    variables_mm: dict[str, float]
    inband_rl_db: float
    inband_il_db: float
    cme_residual: float
    step_norm_mm: float
    elapsed_s: float
    accepted: bool
    note: str = ""
    s2p_path: str = ""
    worst_case_rl_db: float | None = None
    adjoint_cols_updated: int = 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "iteration": self.iteration,
            "stage": self.stage,
            "variables_mm": {k: round(float(v), 4) for k, v in self.variables_mm.items()},
            "inband_rl_db": round(float(self.inband_rl_db), 3),
            "inband_il_db": round(float(self.inband_il_db), 3),
            "cme_residual": round(float(self.cme_residual), 5),
            "step_norm_mm": round(float(self.step_norm_mm), 4),
            "elapsed_s": round(float(self.elapsed_s), 2),
            "accepted": bool(self.accepted),
            "note": self.note,
            "s2p_path": self.s2p_path,
        }
        if self.worst_case_rl_db is not None:
            out["worst_case_rl_db"] = round(float(self.worst_case_rl_db), 2)
        if self.adjoint_cols_updated > 0:
            out["adjoint_cols_updated"] = int(self.adjoint_cols_updated)
        return out


@dataclass
class PlanarAsmJobState:
    job_id: str
    job_dir: Path
    filter_kind: str
    order: int
    target_rl_db: float
    max_iterations: int
    two_stage_siw: bool
    snap_grid_mm: float
    active_vars: list[str]
    project_path: str
    status: str = "queued"
    stage: str = "init"
    message: str = "初始化平面 / SIW HFSS 自动闭环任务..."
    current_iter: int = 0
    best_rl_db: float = -1.0
    best_il_db: float = 99.0
    best_residual: float = 1e9
    best_vars_mm: dict[str, float] = field(default_factory=dict)
    best_payload: dict[str, Any] = field(default_factory=dict)
    best_s2p_path: str = ""
    best_s_params: dict[str, list[float]] = field(default_factory=dict)
    history: list[PlanarAsmIterRecord] = field(default_factory=list)
    writeback_result: dict[str, Any] | None = None
    tolerance_margin_report: dict[str, Any] | None = None
    used_adjoint_derivatives: bool = False
    used_design_centering: bool = False
    started_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    stop_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "job_dir": str(self.job_dir),
            "engine": "planar_siw_asm",
            "filter_kind": self.filter_kind,
            "order": self.order,
            "status": self.status,
            "stage": self.stage,
            "message": self.message,
            "target_rl_db": round(self.target_rl_db, 2),
            "max_iterations": self.max_iterations,
            "two_stage_siw": self.two_stage_siw,
            "snap_grid_mm": self.snap_grid_mm,
            "current_iter": self.current_iter,
            "active_vars": list(self.active_vars),
            "project_path": self.project_path,
            "best_rl_db": round(self.best_rl_db, 3) if self.best_rl_db >= 0.0 else None,
            "best_il_db": round(self.best_il_db, 3) if self.best_il_db < 90.0 else None,
            "best_residual": round(self.best_residual, 5) if self.best_residual < 1e8 else None,
            "best_vars_mm": {k: round(float(v), 4) for k, v in list(self.best_vars_mm.items())},
            "best_payload": copy.deepcopy(self.best_payload),
            "best_s2p_path": self.best_s2p_path,
            "best_s_params": copy.deepcopy(self.best_s_params),
            "history": [h.to_dict() for h in list(self.history)],
            "writeback_result": copy.deepcopy(self.writeback_result),
            "tolerance_margin_report": copy.deepcopy(self.tolerance_margin_report),
            "used_adjoint_derivatives": self.used_adjoint_derivatives,
            "used_design_centering": self.used_design_centering,
            "elapsed_s": round(max(0.0, self.updated_at - self.started_at), 2),
        }


def _snap_mm(val: float, grid_mm: float = 0.01) -> float:
    if grid_mm <= 0.0:
        return round(float(val), 5)
    return round(round(float(val) / grid_mm) * grid_mm, 5)


def is_matrix_symmetric(mat: np.ndarray, tol: float = 2e-3) -> bool:
    """Return True when an (N+2)x(N+2) coupling matrix is port-to-port mirror symmetric (incl. cross-couplings)."""
    arr = np.asarray(mat, dtype=np.float64)
    n = arr.shape[0] - 2
    if n < 2 or arr.shape != (n + 2, n + 2):
        return False
    # Check port-to-resonator couplings (including potential S-L or multi-port taps)
    for k in range(1, n + 1):
        mk = n + 1 - k
        if abs(abs(arr[0, k]) - abs(arr[mk, n + 1])) > tol:
            return False
    # Check ALL resonator self & mutual couplings with SIGNED symmetry (matching coaxial Auto-ASM)
    for i in range(1, n + 1):
        mi = n + 1 - i
        if abs(arr[i, i] - arr[mi, mi]) > tol:
            return False
        for j in range(i + 1, n + 1):
            mj = n + 1 - j
            if abs(arr[i, j] - arr[mj, mi]) > tol:
                return False
    return True


def build_planar_asm_var_plan(
    payload: dict[str, Any],
    target_matrix: np.ndarray,
    *,
    symmetric: bool | None = None,
) -> list[PlanarAsmVarSpec]:
    """Construct an ordered, physically bounded optimization variable plan for any Planar / SIW payload."""
    kind = str(payload.get("filter_kind", ""))
    if kind not in PLANAR_SIW_KINDS:
        raise ValueError(f"Unsupported planar/SIW filter_kind for Planar Auto-ASM: {kind!r}")

    mat = np.asarray(target_matrix, dtype=np.float64)
    n = mat.shape[0] - 2
    use_sym = is_matrix_symmetric(mat) if symmetric is None else bool(symmetric)
    plan: list[PlanarAsmVarSpec] = []

    if kind == "siw_cavity":
        cavs = list(payload.get("siw_cavities") or [])
        irises = list(payload.get("siw_iris_apertures") or [])
        shape = str(payload.get("siw_cavity_shape", "rectangular"))
        feed_type = str(payload.get("siw_feed_type", "microstrip_taper"))
        n_cav = len(cavs)
        if n_cav != n:
            raise ValueError(f"SIW cavity count ({n_cav}) does not match matrix order ({n}).")

        # 1. Cavity resonance dimensions (L_siw for rectangular, D_siw for circular/hexagonal)
        n_unique_cav = (n + 1) // 2 if use_sym else n
        for idx in range(n_unique_cav):
            mirror = n - 1 - idx
            idxs = (idx, mirror) if (use_sym and mirror != idx) else (idx,)
            dim0 = float(cavs[idx][3] if shape == "rectangular" else cavs[idx][2])
            cm_pairs = tuple((k + 1, k + 1) for k in idxs)
            plan.append(
                PlanarAsmVarSpec(
                    name=f"cav_dim_{idx + 1}",
                    kind="cav_dim",
                    indices=idxs,
                    init_val=dim0,
                    lo=max(0.8, 0.78 * dim0),
                    hi=1.22 * dim0,
                    max_step=max(0.06, 0.04 * dim0),
                    cm_pairs=cm_pairs,
                    expected_sign=+1.0,
                )
            )

        # 2. Main-line inter-cavity inductive iris widths (i, i+1)
        cav_w_min = min(float(c[2]) for c in cavs)
        iris_lookup: dict[tuple[int, int], int] = {}
        for a_idx, ap in enumerate(irises):
            ii, jj = int(ap[0]), int(ap[1])
            iris_lookup[(min(ii, jj), max(ii, jj))] = a_idx

        n_unique_iris = n // 2 if use_sym else max(0, n - 1)
        for k in range(1, n_unique_iris + 1):
            pair = (k, k + 1)
            m_pair = (n - k, n - k + 1)
            if pair not in iris_lookup:
                continue
            a_idx = iris_lookup[pair]
            idxs_list = [a_idx]
            cm_list = [pair]
            if use_sym and m_pair != pair and m_pair in iris_lookup:
                idxs_list.append(iris_lookup[m_pair])
                cm_list.append(m_pair)
            w0 = float(irises[a_idx][2])
            plan.append(
                PlanarAsmVarSpec(
                    name=f"iris_w_{k}_{k + 1}",
                    kind="iris_w",
                    indices=tuple(idxs_list),
                    init_val=w0,
                    lo=max(0.35, 0.48 * w0),
                    hi=max(w0, min(0.88 * cav_w_min, 1.55 * w0)),
                    max_step=max(0.08, 0.08 * w0),
                    cm_pairs=tuple(cm_list),
                    expected_sign=+1.0,
                )
            )

        # 2b. Non-adjacent positive inductive cross_iris apertures (j >= i + 2)
        seen_cross: set[tuple[int, int]] = set()
        for (ii, jj), a_idx in sorted(iris_lookup.items()):
            if 1 <= ii <= n and 1 <= jj <= n and (jj - ii) >= 2:
                if (ii, jj) in seen_cross:
                    continue
                m_pair = (min(n + 1 - jj, n + 1 - ii), max(n + 1 - jj, n + 1 - ii))
                idxs_c = [a_idx]
                cm_c = [(ii, jj)]
                seen_cross.add((ii, jj))
                if use_sym and m_pair != (ii, jj) and m_pair in iris_lookup:
                    idxs_c.append(iris_lookup[m_pair])
                    cm_c.append(m_pair)
                    seen_cross.add(m_pair)
                w0 = float(irises[a_idx][2])
                plan.append(
                    PlanarAsmVarSpec(
                        name=f"cross_iris_{ii}_{jj}",
                        kind="cross_iris_w",
                        indices=tuple(idxs_c),
                        init_val=w0,
                        lo=max(0.30, 0.45 * w0),
                        hi=max(w0, min(0.85 * cav_w_min, 1.60 * w0)),
                        max_step=max(0.06, 0.08 * w0),
                        cm_pairs=tuple(cm_c),
                        expected_sign=+1.0,
                    )
                )

        # 3. External coupling (I/O iris throat width or coax probe inset)
        if feed_type == "coax_probe":
            inset0 = float(payload.get("probe_inset_mm", 1.2))
            plan.append(
                PlanarAsmVarSpec(
                    name="probe_inset",
                    kind="probe_inset",
                    indices=(0,),
                    init_val=inset0,
                    lo=min(inset0, max(0.25, 0.35 * inset0)),
                    hi=max(inset0, min(0.45 * cav_w_min, 1.80 * inset0)),
                    max_step=max(0.06, 0.10 * inset0),
                    cm_pairs=((0, 1), (n, n + 1)),
                    expected_sign=+1.0,
                )
            )
        else:
            has_in = (0, 1) in iris_lookup
            has_out = (n, n + 1) in iris_lookup
            if use_sym:
                io_idxs: list[int] = []
                if has_in:
                    io_idxs.append(iris_lookup[(0, 1)])
                if has_out:
                    io_idxs.append(iris_lookup[(n, n + 1)])
                if io_idxs:
                    w_io0 = float(irises[io_idxs[0]][2])
                    plan.append(
                        PlanarAsmVarSpec(
                            name="io_iris_w",
                            kind="io_iris_w",
                            indices=tuple(io_idxs),
                            init_val=w_io0,
                            lo=min(w_io0, max(0.45, 0.50 * w_io0)),
                            hi=max(w_io0, min(0.90 * cav_w_min, 1.60 * w_io0)),
                            max_step=max(0.08, 0.08 * w_io0),
                            cm_pairs=((0, 1), (n, n + 1)),
                            expected_sign=+1.0,
                        )
                    )
            else:
                if has_in:
                    in_idx = iris_lookup[(0, 1)]
                    w_in0 = float(irises[in_idx][2])
                    plan.append(
                        PlanarAsmVarSpec(
                            name="io_iris_in",
                            kind="io_iris_w",
                            indices=(in_idx,),
                            init_val=w_in0,
                            lo=min(w_in0, max(0.45, 0.50 * w_in0)),
                            hi=max(w_in0, min(0.90 * cav_w_min, 1.60 * w_in0)),
                            max_step=max(0.08, 0.08 * w_in0),
                            cm_pairs=((0, 1),),
                            expected_sign=+1.0,
                        )
                    )
                if has_out:
                    out_idx = iris_lookup[(n, n + 1)]
                    w_out0 = float(irises[out_idx][2])
                    plan.append(
                        PlanarAsmVarSpec(
                            name="io_iris_out",
                            kind="io_iris_w",
                            indices=(out_idx,),
                            init_val=w_out0,
                            lo=min(w_out0, max(0.45, 0.50 * w_out0)),
                            hi=max(w_out0, min(0.90 * cav_w_min, 1.60 * w_out0)),
                            max_step=max(0.08, 0.08 * w_out0),
                            cm_pairs=((n, n + 1),),
                            expected_sign=+1.0,
                        )
                    )

        # 4. Optional top-metal capacitive cross-coupling slot length
        slots = list(payload.get("siw_cross_slots") or [])
        if slots:
            sl0 = float(slots[0][2])
            best_cc = (1, n)
            best_mag = 0.0
            for r in range(1, n + 1):
                for c in range(r + 2, n + 1):
                    if abs(mat[r, c]) > best_mag:
                        best_mag = abs(mat[r, c])
                        best_cc = (r, c)
            plan.append(
                PlanarAsmVarSpec(
                    name="cross_slot_l",
                    kind="cross_slot",
                    indices=(0,),
                    init_val=sl0,
                    lo=min(sl0, max(0.40, 0.50 * sl0)),
                    hi=max(sl0, min(0.85 * cav_w_min, 1.50 * sl0)),
                    max_step=max(0.06, 0.08 * sl0),
                    cm_pairs=(best_cc,),
                    expected_sign=+1.0,
                )
            )
        return plan

    if kind == "waveguide_iris":
        cav_lens = [float(v) for v in (payload.get("cavity_lengths_mm") or [])]
        iris_ws = [float(v) for v in (payload.get("iris_widths_mm") or [])]
        a_mm = float(payload.get("a_mm") or 22.86)
        if not cav_lens or not iris_ws:
            raise ValueError("Missing cavity_lengths_mm / iris_widths_mm in waveguide_iris payload.")
        n_c = len(cav_lens)
        n_cu = (n_c + 1) // 2 if use_sym else n_c
        for idx in range(n_cu):
            mirror = n_c - 1 - idx
            idxs = (idx, mirror) if (use_sym and mirror != idx) else (idx,)
            l0 = cav_lens[idx]
            plan.append(
                PlanarAsmVarSpec(
                    name=f"wg_cav_len_{idx + 1}",
                    kind="cav_dim",
                    indices=idxs,
                    init_val=l0,
                    lo=min(l0, max(1.0, 0.72 * l0)),
                    hi=max(l0, 1.28 * l0),
                    max_step=max(0.10, 0.06 * l0),
                    cm_pairs=tuple((k + 1, k + 1) for k in idxs if k + 1 <= n),
                    expected_sign=+1.0,
                )
            )
        n_ir = len(iris_ws)
        n_iru = (n_ir + 1) // 2 if use_sym else n_ir
        for idx in range(n_iru):
            mirror = n_ir - 1 - idx
            idxs = (idx, mirror) if (use_sym and mirror != idx) else (idx,)
            w0 = iris_ws[idx]
            is_io = idx == 0 or (idx == n_ir - 1)
            if idx == 0:
                cm_pairs = ((0, 1), (n, n + 1)) if use_sym else ((0, 1),)
                vname = "wg_io_iris" if use_sym else "wg_io_iris_in"
            elif idx == n_ir - 1 and not use_sym:
                cm_pairs = ((n, n + 1),)
                vname = "wg_io_iris_out"
            else:
                pair = (idx, idx + 1)
                m_pair = (n - idx, n - idx + 1)
                cm_pairs = (pair, m_pair) if (use_sym and m_pair != pair) else (pair,)
                vname = f"wg_iris_{idx}_{idx + 1}"
            plan.append(
                PlanarAsmVarSpec(
                    name=vname,
                    kind="io_iris_w" if is_io else "iris_w",
                    indices=idxs,
                    init_val=w0,
                    lo=min(w0, max(0.35, 0.12 * a_mm)),
                    hi=max(w0, min(0.95 * a_mm, 1.45 * w0)),
                    max_step=max(0.08, 0.07 * w0),
                    cm_pairs=cm_pairs,
                    expected_sign=+1.0,
                )
            )
        raw_cross = payload.get("cross_iris") or []
        for c_idx, item in enumerate(raw_cross):
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            ci, cj, cw0 = int(item[0]), int(item[1]), float(item[2])
            if cw0 <= 1e-4 or abs(ci - cj) <= 1:
                continue
            lo_c, hi_c = (ci, cj) if ci < cj else (cj, ci)
            cav_col_l = cav_lens[lo_c] if lo_c < len(cav_lens) else a_mm
            plan.append(
                PlanarAsmVarSpec(
                    name=f"wg_cross_{lo_c + 1}_{hi_c + 1}",
                    kind="cross_iris_w",
                    indices=(c_idx,),
                    init_val=cw0,
                    lo=min(cw0, max(0.35, 0.12 * cav_col_l)),
                    hi=max(cw0, min(0.92 * cav_col_l, 1.50 * cw0)),
                    max_step=max(0.08, 0.08 * cw0),
                    cm_pairs=((lo_c + 1, hi_c + 1),),
                    expected_sign=+1.0,
                )
            )
        return plan

    # --- Microstrip topologies ---
    from app.core.dfm_pcb import PROCESS_LIMITS

    _tier_key = str(payload.get("process_tier") or "rf_precision_pcb").strip().lower()
    _tier_lim = PROCESS_LIMITS.get(_tier_key, PROCESS_LIMITS["rf_precision_pcb"])
    _raw_min_gap = payload.get("min_gap_mm")
    _dfm_min_gap = (
        max(0.015, float(_raw_min_gap))
        if (_raw_min_gap is not None and float(_raw_min_gap) > 0.0)
        else float(_tier_lim.min_gap_mm)
    )
    lengths = [float(v) for v in (payload.get("strip_lengths_mm") or [])]
    gaps = [float(v) for v in (payload.get("gaps_mm") or [])]
    if not lengths:
        raise ValueError(f"Missing strip_lengths_mm in {kind} payload.")

    if kind in ("microstrip_stepped_lpf", "microstrip_radial_stub", "microstrip_spiral_lc"):
        n_sec = len(lengths)
        # Even-order LC ladders (L1-C2-L3-C4) are anti-symmetric, and goal-optimized odd-order
        # LPFs can have asymmetric stagger-tuned stubs: only pair mirrored sections when genuinely symmetric.
        is_actually_sym = (n_sec % 2 == 1) and all(
            abs(lengths[k] - lengths[n_sec - 1 - k]) < 0.05 for k in range(n_sec // 2)
        )
        eff_lpf_sym = use_sym and is_actually_sym
        n_u = (n_sec + 1) // 2 if eff_lpf_sym else n_sec
        for idx in range(n_u):
            mirror = n_sec - 1 - idx
            idxs = (idx, mirror) if (eff_lpf_sym and mirror != idx) else (idx,)
            l0 = lengths[idx]
            plan.append(
                PlanarAsmVarSpec(
                    name=f"sec_len_{idx + 1}",
                    kind="sec_len",
                    indices=idxs,
                    init_val=l0,
                    lo=min(l0, max(0.35, 0.60 * l0)),
                    hi=max(l0, 1.45 * l0),
                    max_step=max(0.08, 0.06 * l0),
                    cm_pairs=(),
                    expected_sign=+1.0,
                )
            )
        return plan

    if kind == "microstrip_coupled_line":
        n_sec = len(lengths)
        is_tapped_cl = str(payload.get("feed_mode") or "").lower() == "tapped" or (len(gaps) == n - 1 and n_sec == n - 1)
        if is_tapped_cl and n_sec < n:
            # Wong tapped-line: n_sec == N-1 interior coupled stages; each stage s couples resonators (s+1, s+2)
            n_su = (n_sec + 1) // 2 if use_sym else n_sec
            for s_idx in range(n_su):
                mirror_s = n_sec - 1 - s_idx
                sec_idxs = [s_idx, mirror_s] if (use_sym and mirror_s != s_idx) else [s_idx]
                cm_set: list[tuple[int, int]] = []
                for si in sec_idxs:
                    for ri in (si + 1, si + 2):
                        if 1 <= ri <= n and (ri, ri) not in cm_set:
                            cm_set.append((ri, ri))
                l0 = float(np.mean([lengths[k] for k in sec_idxs]))
                plan.append(
                    PlanarAsmVarSpec(
                        name=f"res_len_{s_idx + 1}",
                        kind="res_len",
                        indices=tuple(sorted(set(sec_idxs))),
                        init_val=l0,
                        lo=min(l0, max(0.80, 0.78 * l0)),
                        hi=max(l0, 1.22 * l0),
                        max_step=max(0.08, 0.05 * l0),
                        cm_pairs=tuple(cm_set),
                        expected_sign=+1.0,
                    )
                )
        else:
            # Map N resonators 1-to-1 onto disjoint section-length groups covering ALL 0..n_sec-1 sections
            n_res_u = (n + 1) // 2 if use_sym else n
            for r_idx in range(n_res_u):
                mirror_r = n - 1 - r_idx
                if use_sym:
                    if r_idx == 0:
                        sec_idxs = [0] + ([n_sec - 1] if n_sec - 1 != 0 else [])
                        if n == 2 and n_sec == 3:
                            sec_idxs.append(1)
                    else:
                        s_lo = min(r_idx, n_sec - 1)
                        s_hi = n_sec - 1 - s_lo
                        sec_idxs = [s_lo]
                        if s_hi != s_lo:
                            sec_idxs.append(s_hi)
                        if r_idx == n_res_u - 1 and (n_sec % 2 == 1) and (n_sec // 2) not in sec_idxs:
                            sec_idxs.append(n_sec // 2)
                    cm_pairs = (
                        ((r_idx + 1, r_idx + 1), (mirror_r + 1, mirror_r + 1))
                        if mirror_r != r_idx
                        else ((r_idx + 1, r_idx + 1),)
                    )
                else:
                    # Asymmetric disjoint partition: resonators 0..n-2 own section [r_idx];
                    # final resonator n-1 owns remaining tail sections [n-1..n_sec-1] (0 overlap, 100% coverage)
                    if r_idx < n - 1:
                        sec_idxs = [min(r_idx, n_sec - 1)]
                    else:
                        sec_idxs = list(range(min(r_idx, n_sec - 1), n_sec))
                    cm_pairs = ((r_idx + 1, r_idx + 1),)
                l0 = float(np.mean([lengths[k] for k in sec_idxs]))
                plan.append(
                    PlanarAsmVarSpec(
                        name=f"res_len_{r_idx + 1}",
                        kind="res_len",
                        indices=tuple(sorted(set(sec_idxs))),
                        init_val=l0,
                        lo=min(l0, max(0.80, 0.78 * l0)),
                        hi=max(l0, 1.22 * l0),
                        max_step=max(0.08, 0.05 * l0),
                        cm_pairs=cm_pairs,
                        expected_sign=+1.0,
                    )
                )

        n_g = len(gaps)
        n_gu = (n_g + 1) // 2 if use_sym else n_g
        for idx in range(n_gu):
            mirror = n_g - 1 - idx
            idxs = (idx, mirror) if (use_sym and mirror != idx) else (idx,)
            g0 = gaps[idx]
            if is_tapped_cl:
                pair = (idx + 1, idx + 2)
                m_pair = (n - 1 - idx, n - idx)
                cm_pairs = (pair, m_pair) if (use_sym and m_pair != pair) else (pair,)
                vname = f"gap_{idx + 1}_{idx + 2}"
            elif idx == 0:
                cm_pairs = ((0, 1), (n, n + 1)) if use_sym else ((0, 1),)
                vname = "io_gap"
            elif idx == n_g - 1 and not use_sym:
                cm_pairs = ((n, n + 1),)
                vname = "io_gap_out"
            else:
                pair = (idx, idx + 1)
                m_pair = (n - idx, n - idx + 1)
                cm_pairs = (pair, m_pair) if (use_sym and m_pair != pair) else (pair,)
                vname = f"gap_{idx}_{idx + 1}"
            plan.append(
                PlanarAsmVarSpec(
                    name=vname,
                    kind="gap",
                    indices=idxs,
                    init_val=g0,
                    lo=min(g0, max(_dfm_min_gap, 0.45 * g0)),
                    hi=max(g0, min(4.0, 2.20 * g0)),
                    max_step=max(0.03, 0.12 * g0),
                    cm_pairs=cm_pairs,
                    expected_sign=-1.0,
                )
            )
        if is_tapped_cl and (
            payload.get("tap_offset_mm") is not None or payload.get("tap_offset_in_mm") is not None
        ):
            tap_base = float(payload.get("tap_offset_mm") or payload.get("tap_offset_in_mm") or 1.5)
            tap_in0 = float(payload.get("tap_offset_in_mm") if payload.get("tap_offset_in_mm") is not None else tap_base)
            tap_out0 = float(payload.get("tap_offset_out_mm") if payload.get("tap_offset_out_mm") is not None else tap_base)
            max_arm = max(0.8, 0.85 * float(lengths[0])) if lengths else 4.0
            if use_sym:
                t0 = 0.5 * (tap_in0 + tap_out0)
                plan.append(
                    PlanarAsmVarSpec(
                        name="tap_offset",
                        kind="tap_offset",
                        indices=(0, 1),
                        init_val=t0,
                        lo=min(t0, max(0.15, 0.30 * t0)),
                        hi=max(t0, min(max_arm, 2.0 * t0)),
                        max_step=max(0.05, 0.12 * t0),
                        cm_pairs=((0, 1), (n, n + 1)),
                        expected_sign=+1.0,
                    )
                )
            else:
                plan.append(
                    PlanarAsmVarSpec(
                        name="tap_offset_in",
                        kind="tap_offset",
                        indices=(0,),
                        init_val=tap_in0,
                        lo=min(tap_in0, max(0.15, 0.30 * tap_in0)),
                        hi=max(tap_in0, min(max_arm, 2.0 * tap_in0)),
                        max_step=max(0.05, 0.12 * tap_in0),
                        cm_pairs=((0, 1),),
                        expected_sign=+1.0,
                    )
                )
                plan.append(
                    PlanarAsmVarSpec(
                        name="tap_offset_out",
                        kind="tap_offset",
                        indices=(1,),
                        init_val=tap_out0,
                        lo=min(tap_out0, max(0.15, 0.30 * tap_out0)),
                        hi=max(tap_out0, min(max_arm, 2.0 * tap_out0)),
                        max_step=max(0.05, 0.12 * tap_out0),
                        cm_pairs=((n, n + 1),),
                        expected_sign=+1.0,
                    )
                )
        return plan

    # Hairpin / Open-Loop / Interdigital: N resonators, N-1 gaps, tap_offset (+ optional cross_gap)
    n_res = len(lengths)
    n_u = (n_res + 1) // 2 if use_sym else n_res
    for idx in range(n_u):
        mirror = n_res - 1 - idx
        idxs = (idx, mirror) if (use_sym and mirror != idx) else (idx,)
        l0 = lengths[idx]
        plan.append(
            PlanarAsmVarSpec(
                name=f"res_len_{idx + 1}",
                kind="res_len",
                indices=idxs,
                init_val=l0,
                lo=min(l0, max(1.0, 0.78 * l0)),
                hi=max(l0, 1.22 * l0),
                max_step=max(0.08, 0.05 * l0),
                cm_pairs=tuple((k + 1, k + 1) for k in idxs if k + 1 <= n),
                expected_sign=+1.0,
            )
        )

    n_g = len(gaps)
    n_gu = (n_g + 1) // 2 if use_sym else n_g
    for idx in range(n_gu):
        mirror = n_g - 1 - idx
        idxs = (idx, mirror) if (use_sym and mirror != idx) else (idx,)
        g0 = gaps[idx]
        pair = (idx + 1, idx + 2)
        m_pair = (n - 1 - idx, n - idx)
        cm_pairs = (pair, m_pair) if (use_sym and m_pair != pair) else (pair,)
        plan.append(
            PlanarAsmVarSpec(
                name=f"gap_{idx + 1}_{idx + 2}",
                kind="gap",
                indices=idxs,
                init_val=g0,
                lo=min(g0, max(_dfm_min_gap, 0.45 * g0)),
                hi=max(g0, min(5.0, 2.20 * g0)),
                max_step=max(0.04, 0.12 * g0),
                cm_pairs=cm_pairs,
                expected_sign=-1.0,
            )
        )

    if payload.get("tap_offset_mm") is not None or payload.get("tap_offset_in_mm") is not None or payload.get("tap_offset_out_mm") is not None:
        raw_tap_base = (
            payload.get("tap_offset_mm")
            if payload.get("tap_offset_mm") is not None
            else (
                payload.get("tap_offset_in_mm")
                if payload.get("tap_offset_in_mm") is not None
                else payload.get("tap_offset_out_mm")
            )
        )
        tap_base = float(raw_tap_base) if raw_tap_base is not None else 0.5
        tap_in0 = float(payload.get("tap_offset_in_mm") if payload.get("tap_offset_in_mm") is not None else tap_base)
        tap_out0 = float(payload.get("tap_offset_out_mm") if payload.get("tap_offset_out_mm") is not None else tap_base)
        is_folded_ol = (
            kind == "microstrip_open_loop"
            and (payload.get("cross_coupling_gap_mm") is not None or bool(payload.get("cross_coupling_gaps")))
            and n >= 4
            and n % 2 == 0
        )
        col_elec_0 = False
        if is_folded_ol:
            pair_1n_found = False
            for item in payload.get("cross_coupling_gaps") or ():
                if isinstance(item, (list, tuple)) and len(item) >= 4:
                    a_i, b_j = min(int(item[0]), int(item[1])), max(int(item[0]), int(item[1]))
                    if (a_i, b_j) == (1, n) and float(item[2]) > 0.0:
                        col_elec_0 = bool(item[3])
                        pair_1n_found = True
                        break
            if not pair_1n_found:
                col_elec_0 = bool(payload.get("cross_coupling_electric", True))

        def _tap_upper(t0: float, len_end: float) -> float:
            if kind == "microstrip_open_loop":
                w0 = float((payload.get("strip_widths_mm") or [1.0])[0])
                feed_w = float(payload.get("feed_width_mm", w0))
                miter0 = max(0.0, float(payload.get("miter_cut_mm") or 0.0))
                side0 = float(
                    max(3.5 * w0, 0.25 * (len_end + float(payload.get("open_loop_gap_mm", 0.4))) + w0)
                )
                travel = max(0.0, 0.5 * side0 - 0.5 * feed_w - 0.15 * w0 - miter0)
                if is_folded_ol:
                    back_span = max(0.0, 0.5 * (side0 - feed_w)) if col_elec_0 else 0.0
                    return max(t0, back_span + 2.0 * travel)
                return max(t0, max(0.25, travel))
            if kind == "microstrip_interdigital":
                return max(t0, min(0.92 * len_end, 1.80 * t0))
            if kind == "microstrip_stub_lc":
                feed_w = float(payload.get("feed_width_mm", 0.5))
                stages_p = payload.get("stages") or []
                l_ind_end = (
                    float(stages_p[0].get("l_ind_mm", 0.62 * len_end))
                    if stages_p and isinstance(stages_p[0], dict)
                    else 0.62 * len_end
                )
                return max(t0, max(0.25, l_ind_end - 0.5 * feed_w))
            return max(t0, min(0.45 * len_end, 2.20 * t0))

        def _tap_step(initial: float, upper: float) -> float:
            if kind == "microstrip_open_loop":
                if is_folded_ol and col_elec_0:
                    return min(upper, max(0.40, min(1.10, 0.28 * max(initial, 1.5))))
                return min(upper, max(0.4, 0.12 * upper))
            return max(0.06, 0.12 * initial)

        tap_in_hi = _tap_upper(tap_in0, lengths[0])
        tap_out_hi = _tap_upper(tap_out0, lengths[-1])
        tap_in0 = min(tap_in0, tap_in_hi)
        tap_out0 = min(tap_out0, tap_out_hi)
        if use_sym:
            tap0 = 0.5 * (tap_in0 + tap_out0)
            tap_hi = min(tap_in_hi, tap_out_hi) if is_folded_ol else _tap_upper(tap0, lengths[0])
            tap0 = min(tap0, tap_hi)
            plan.append(
                PlanarAsmVarSpec(
                    name="tap_offset",
                    kind="tap_offset",
                    indices=(0, 1),
                    init_val=tap0,
                    lo=0.0 if is_folded_ol else min(tap0, max(0.15, 0.35 * tap0)),
                    hi=tap_hi,
                    max_step=_tap_step(tap0, tap_hi),
                    cm_pairs=((0, 1), (n, n + 1)),
                    expected_sign=+1.0,
                )
            )
        else:
            plan.append(
                PlanarAsmVarSpec(
                    name="tap_offset_in",
                    kind="tap_offset",
                    indices=(0,),
                    init_val=tap_in0,
                    lo=0.0 if is_folded_ol else min(tap_in0, max(0.15, 0.35 * tap_in0)),
                    hi=tap_in_hi,
                    max_step=_tap_step(tap_in0, tap_in_hi),
                    cm_pairs=((0, 1),),
                    expected_sign=+1.0,
                )
            )
            plan.append(
                PlanarAsmVarSpec(
                    name="tap_offset_out",
                    kind="tap_offset",
                    indices=(1,),
                    init_val=tap_out0,
                    lo=0.0 if is_folded_ol else min(tap_out0, max(0.15, 0.35 * tap_out0)),
                    hi=tap_out_hi,
                    max_step=_tap_step(tap_out0, tap_out_hi),
                    cm_pairs=((n, n + 1),),
                    expected_sign=+1.0,
                )
            )

    cross_gaps = payload.get("cross_coupling_gaps") or []
    if kind == "microstrip_open_loop" and (cross_gaps or payload.get("cross_coupling_gap_mm") is not None):
        # The CAD builder gives explicit pair entries priority over the scalar.
        gap_by_pair = {
            (min(i, j), max(i, j)): float(gap)
            for i, j, gap, _ in cross_gaps
            if 1 <= min(i, j) and max(i, j) <= n and abs(i - j) >= 2 and gap > 0
        }
        if gap_by_pair:
            best_cc = max(gap_by_pair, key=lambda pair: abs(mat[pair]))
            cg0 = gap_by_pair[best_cc]
        else:
            best_cc = (1, n)
            cg0 = float(payload["cross_coupling_gap_mm"])
        plan.append(
            PlanarAsmVarSpec(
                name="cross_gap",
                kind="cross_gap",
                indices=(0,),
                init_val=cg0,
                lo=min(cg0, max(0.12, 0.40 * cg0)),
                hi=max(cg0, min(5.0, 2.50 * cg0)),
                max_step=max(0.04, 0.12 * cg0),
                cm_pairs=(best_cc,),
                expected_sign=-1.0,
            )
        )

    return plan


def _relayout_siw_cavities(
    base_cavs: list[list[float]],
    new_dims: list[float],
    irises: list[list[float]],
    *,
    shape: str,
    layout: str,
) -> list[list[float]]:
    """Re-center SIW cavities accurately after dimension/iris edits for all shapes & layouts."""
    n = len(base_cavs)
    updated = [list(c) for c in base_cavs]
    if n == 0:
        return updated

    iris_w_map: dict[tuple[int, int], float] = {}
    for ap in irises:
        ii, jj = int(ap[0]), int(ap[1])
        iris_w_map[(min(ii, jj), max(ii, jj))] = float(ap[2])

    if shape == "rectangular":
        for i in range(n):
            updated[i][3] = float(new_dims[i])
        if layout == "inline":
            total_l = sum(c[3] for c in updated)
            x_cursor = -0.5 * total_l
            for i in range(n):
                li = updated[i][3]
                updated[i][0] = round(x_cursor + 0.5 * li, 5)
                x_cursor += li
        elif layout == "folded_cq" and n >= 4:
            # Keep centered around x=0 just like siw_synth.py so cross-slots & port edges remain aligned
            half = n // 2
            if n % 2 == 1:
                top_total = sum(updated[i][3] for i in range(half))
                bot_total = sum(updated[i][3] for i in range(half + 1, n))
                row_max = max(top_total, bot_total)
                apex_l = updated[half][3]
                x_turn = 0.5 * (row_max + apex_l) - apex_l
                x_l = x_turn - top_total
                for i in range(half):
                    li = updated[i][3]
                    updated[i][0] = round(x_l + 0.5 * li, 5)
                    x_l += li
                updated[half][0] = round(x_turn + 0.5 * apex_l, 5)
                updated[half][1] = 0.0
                x_r = x_turn
                for i in range(half + 1, n):
                    li = updated[i][3]
                    updated[i][0] = round(x_r - 0.5 * li, 5)
                    x_r -= li
            else:
                top_total = sum(updated[i][3] for i in range(half))
                bot_total = sum(updated[i][3] for i in range(half, n))
                row_max = max(top_total, bot_total)
                x_right_hinge = 0.5 * row_max
                x_l = x_right_hinge - top_total
                for i in range(half):
                    li = updated[i][3]
                    updated[i][0] = round(x_l + 0.5 * li, 5)
                    x_l += li
                x_r = x_right_hinge
                for i in range(half, n):
                    li = updated[i][3]
                    updated[i][0] = round(x_r - 0.5 * li, 5)
                    x_r -= li
        elif layout == "triplet_ct" and n >= 3:
            # Preserve base-row (-Y) vs staggered apex-row (+Y) membership from base_cavs
            y_vals = [float(c[1]) for c in base_cavs]
            y_thresh = 0.5 * (min(y_vals) + max(y_vals))
            base_idxs = sorted([i for i in range(n) if float(base_cavs[i][1]) <= y_thresh], key=lambda k: float(base_cavs[k][0]))
            apex_idxs = [i for i in range(n) if i not in base_idxs]
            if base_idxs:
                w_base = max(float(updated[i][2]) for i in base_idxs)
                cur_x = 0.0
                edges: dict[int, tuple[float, float]] = {}
                for bi in base_idxs:
                    li = float(updated[bi][3])
                    edges[bi] = (cur_x, cur_x + li)
                    cur_x += li
                # For single-triplet (e.g. N=3), anchor X=0 directly on the triplet T-junction wall
                if len(apex_idxs) == 1 and len(base_idxs) >= 2:
                    ap0 = apex_idxs[0]
                    left_bi = min(base_idxs[:-1], key=lambda bi: abs(float(base_cavs[bi][0]) + 0.5 * float(base_cavs[bi][3]) - float(base_cavs[ap0][0])))
                    x_origin = edges[left_bi][1]
                else:
                    x_origin = 0.5 * cur_x
                y_bot = -0.5 * w_base
                for bi in base_idxs:
                    bx0, bx1 = edges[bi]
                    updated[bi][0] = round(0.5 * (bx0 + bx1) - x_origin, 5)
                    updated[bi][1] = round(y_bot, 5)
                for ai in apex_idxs:
                    # Place apex directly above the shared wall of its closest base pair
                    left_bi = min(base_idxs[:-1], key=lambda bi: abs((float(base_cavs[bi][0]) + 0.5 * float(base_cavs[bi][3])) - float(base_cavs[ai][0]))) if len(base_idxs) >= 2 else base_idxs[0]
                    updated[ai][0] = round(edges[left_bi][1] - x_origin, 5)
                    updated[ai][1] = round(y_bot + 0.5 * (w_base + float(updated[ai][2])), 5)
        elif layout == "box_grid" and n >= 4 and n % 2 == 0:
            n_cols = n // 2
            col_ls = [0.5 * (updated[2 * c][3] + updated[2 * c + 1][3]) for c in range(n_cols)]
            cur_x = 0.0
            col_xs: list[float] = []
            for lc in col_ls:
                col_xs.append(cur_x + 0.5 * lc)
                cur_x += lc
            x_mid = 0.5 * cur_x
            for i in range(n):
                col = i // 2
                updated[i][3] = round(col_ls[col], 5)
                updated[i][0] = round(col_xs[col] - x_mid, 5)
        elif layout == "cul_de_sac" and n >= 4 and n % 2 == 0:
            m_half = n // 2
            c_l, p_t, p_b, c_r = m_half - 2, m_half - 1, m_half, m_half + 1
            l_nom = sum(float(updated[i][3]) for i in range(n)) / max(1, n)
            for i in range(n):
                updated[i][3] = round(l_nom, 5)
                if i <= c_l:
                    updated[i][0] = round((-0.5 - (c_l - i)) * l_nom, 5)
                elif i in (p_t, p_b):
                    updated[i][0] = 0.0
                else:
                    updated[i][0] = round((0.5 + (i - c_r)) * l_nom, 5)
        return updated

    # Circular / Hexagonal: scale w_siw and l_siw proportionally
    for i in range(n):
        old_w = max(1e-6, float(base_cavs[i][2]))
        scale = float(new_dims[i]) / old_w
        updated[i][2] = round(float(new_dims[i]), 5)
        updated[i][3] = round(float(base_cavs[i][3]) * scale, 5)

    if layout == "inline":
        xs = [0.0]
        for i in range(n - 1):
            ri = 0.5 * updated[i][2]
            rj = 0.5 * updated[i + 1][2]
            if shape == "circular":
                # Exact Euclidean chord-intersection center distance:
                # D = sqrt(ri^2 - (w_ap/2)^2) + sqrt(rj^2 - (w_ap/2)^2) == sqrt((2R)^2 - w_ap^2) when ri==rj
                w_ap = iris_w_map.get((i + 1, i + 2), 0.0)
                hw = 0.5 * w_ap
                d_chord = math.sqrt(max(0.09 * ri * ri, ri * ri - hw * hw)) + math.sqrt(
                    max(0.09 * rj * rj, rj * rj - hw * hw)
                )
                xs.append(xs[-1] + d_chord)
            else:
                xs.append(xs[-1] + ri + rj)
        x_mid = 0.5 * (xs[0] + xs[-1])
        for i in range(n):
            updated[i][0] = round(xs[i] - x_mid, 5)
    else:
        old_mean = sum(float(c[2]) for c in base_cavs) / n
        new_mean = sum(float(c[2]) for c in updated) / n
        ratio = new_mean / max(1e-6, old_mean)
        cx0 = sum(float(c[0]) for c in base_cavs) / n
        cy0 = sum(float(c[1]) for c in base_cavs) / n
        for i in range(n):
            updated[i][0] = round(cx0 + (float(base_cavs[i][0]) - cx0) * ratio, 5)
            updated[i][1] = round(cy0 + (float(base_cavs[i][1]) - cy0) * ratio, 5)
    return updated


def _resync_siw_cross_slots(
    base_cavs: list[list[float]],
    new_cavs: list[list[float]],
    slots: list[list[float]],
) -> list[list[float]]:
    """Re-anchor every SIW cross-coupling slot midpoint & angle onto updated cavity centers."""
    if not slots or len(base_cavs) != len(new_cavs) or len(new_cavs) < 3:
        return slots
    out_slots: list[list[float]] = []
    n = len(base_cavs)
    for sl in slots:
        sx, sy, sl_len, sl_w, sl_ang = [float(v) for v in sl]
        # Identify the non-adjacent cavity pair whose base midpoint matches (sx, sy)
        best_pair: tuple[int, int] | None = None
        best_dist = 1e9
        for i in range(n):
            for j in range(i + 2, n):
                mx0 = 0.5 * (float(base_cavs[i][0]) + float(base_cavs[j][0]))
                my0 = 0.5 * (float(base_cavs[i][1]) + float(base_cavs[j][1]))
                d = math.hypot(mx0 - sx, my0 - sy)
                if d < best_dist:
                    best_dist = d
                    best_pair = (i, j)
        if best_pair is not None:
            i, j = best_pair
            c1, c2 = new_cavs[i], new_cavs[j]
            mx = round(0.5 * (float(c1[0]) + float(c2[0])), 5)
            my = round(0.5 * (float(c1[1]) + float(c2[1])), 5)
            ang = round(math.degrees(math.atan2(float(c2[1]) - float(c1[1]), float(c2[0]) - float(c1[0]))), 3)
            out_slots.append([mx, my, sl_len, sl_w, ang])
        else:
            out_slots.append([sx, sy, sl_len, sl_w, sl_ang])
    return out_slots


def apply_planar_asm_vector(
    base_payload: dict[str, Any],
    plan: list[PlanarAsmVarSpec],
    x: np.ndarray,
    *,
    snap_grid_mm: float = 0.01,
    equivalent_wall_mode: bool | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Apply a physical parameter vector ``x`` cleanly onto a copy of ``base_payload``."""
    out = copy.deepcopy(base_payload)
    kind = str(out.get("filter_kind", ""))
    var_map: dict[str, float] = {}

    if equivalent_wall_mode is not None and kind == "siw_cavity":
        out["equivalent_wall_mode"] = bool(equivalent_wall_mode)

    if kind == "siw_cavity":
        base_cavs = [list(c) for c in (out.get("siw_cavities") or [])]
        shape = str(out.get("siw_cavity_shape", "rectangular"))
        layout = str(out.get("siw_layout", "inline"))
        new_dims = [float(c[3] if shape == "rectangular" else c[2]) for c in base_cavs]
        irises = [list(a) for a in (out.get("siw_iris_apertures") or [])]
        slots = [list(s) for s in (out.get("siw_cross_slots") or [])]

        io_scale_ratios: list[float] = []
        io_widths_applied: list[float] = []
        for spec, val in zip(plan, x):
            clamped = _snap_mm(float(np.clip(val, spec.lo, spec.hi)), snap_grid_mm)
            var_map[spec.name] = clamped
            if spec.kind == "cav_dim":
                for idx in spec.indices:
                    new_dims[idx] = clamped
            elif spec.kind in ("iris_w", "cross_iris_w"):
                for idx in spec.indices:
                    irises[idx][2] = clamped
            elif spec.kind == "io_iris_w":
                old_io = max(0.2, float(spec.init_val))
                for idx in spec.indices:
                    irises[idx][2] = clamped
                io_scale_ratios.append(clamped / old_io)
                io_widths_applied.append(clamped)
            elif spec.kind == "probe_inset":
                out["probe_inset_mm"] = clamped
            elif spec.kind == "cross_slot" and slots:
                for idx in spec.indices:
                    if idx < len(slots):
                        slots[idx][2] = clamped

        if io_scale_ratios and "taper_width_mm" in out:
            t0 = float(base_payload.get("taper_width_mm", out["taper_width_mm"]))
            # For symmetric I/O scale proportionally; for asymmetric I/O bound taper_width_mm <= min(w_io_in, w_io_out)
            # so siw_3d.py / hfss_planar_siw.py never clamp the narrower port throat!
            scaled_t = t0 * float(min(io_scale_ratios))
            if io_widths_applied:
                scaled_t = min(scaled_t, float(min(io_widths_applied)))
            out["taper_width_mm"] = _snap_mm(max(0.2, scaled_t), snap_grid_mm)

        new_cavs = _relayout_siw_cavities(base_cavs, new_dims, irises, shape=shape, layout=layout)
        out["siw_cavities"] = new_cavs
        out["siw_iris_apertures"] = irises
        if slots:
            out["siw_cross_slots"] = _resync_siw_cross_slots(base_cavs, new_cavs, slots)
        return out, var_map

    if kind == "waveguide_iris":
        cav_lens = [float(v) for v in (out.get("cavity_lengths_mm") or [])]
        iris_ws = [float(v) for v in (out.get("iris_widths_mm") or [])]
        cross_list = [list(c) for c in (out.get("cross_iris") or [])]
        for spec, val in zip(plan, x):
            clamped = _snap_mm(float(np.clip(val, spec.lo, spec.hi)), snap_grid_mm)
            var_map[spec.name] = clamped
            if spec.kind == "cav_dim":
                for idx in spec.indices:
                    if idx < len(cav_lens):
                        cav_lens[idx] = clamped
            elif spec.kind in ("iris_w", "io_iris_w"):
                for idx in spec.indices:
                    if idx < len(iris_ws):
                        iris_ws[idx] = clamped
            elif spec.kind == "cross_iris_w":
                for idx in spec.indices:
                    if idx < len(cross_list) and len(cross_list[idx]) >= 3:
                        cross_list[idx][2] = clamped
        out["cavity_lengths_mm"] = cav_lens
        out["iris_widths_mm"] = iris_ws
        if cross_list:
            out["cross_iris"] = cross_list
        return out, var_map

    lengths = [float(v) for v in (out.get("strip_lengths_mm") or [])]
    gaps = [float(v) for v in (out.get("gaps_mm") or [])]
    tap_base_value = out.get("tap_offset_mm") or 0.0
    for spec, val in zip(plan, x):
        clamped = _snap_mm(float(np.clip(val, spec.lo, spec.hi)), snap_grid_mm)
        var_map[spec.name] = clamped
        if spec.kind in ("res_len", "sec_len"):
            for idx in spec.indices:
                lengths[idx] = clamped
        elif spec.kind == "gap":
            for idx in spec.indices:
                gaps[idx] = clamped
        elif spec.kind == "tap_offset":
            if 0 in spec.indices and 1 in spec.indices:
                out["tap_offset_mm"] = clamped
                out["tap_offset_in_mm"] = clamped
                out["tap_offset_out_mm"] = clamped
            elif 0 in spec.indices:
                out["tap_offset_in_mm"] = clamped
                other = out.get("tap_offset_out_mm")
                t_other = float(other if other is not None else tap_base_value)
                out["tap_offset_mm"] = round(0.5 * (clamped + t_other), 4)
            elif 1 in spec.indices:
                out["tap_offset_out_mm"] = clamped
                other = out.get("tap_offset_in_mm")
                t_other = float(other if other is not None else tap_base_value)
                out["tap_offset_mm"] = round(0.5 * (t_other + clamped), 4)
            else:
                out["tap_offset_mm"] = clamped
                out["tap_offset_in_mm"] = clamped
                out["tap_offset_out_mm"] = clamped
        elif spec.kind == "cross_gap":
            out["cross_coupling_gap_mm"] = clamped
            if out.get("cross_coupling_gaps"):
                out["cross_coupling_gaps"] = [
                    [i, j, clamped if (min(i, j), max(i, j)) in spec.cm_pairs else gap, electric]
                    for i, j, gap, electric in out["cross_coupling_gaps"]
                ]

    out["strip_lengths_mm"] = lengths
    # Keep per-stage structured metadata synchronized with updated strip_lengths_mm / gaps_mm
    if isinstance(out.get("stages"), list) and len(out["stages"]) == len(lengths):
        synced_stages: list[Any] = []
        for s_idx, st_raw in enumerate(out["stages"]):
            if isinstance(st_raw, dict):
                st_copy = dict(st_raw)
                v_len = round(float(lengths[s_idx]), 4)
                st_copy["length_mm"] = v_len
                role_s = str(st_copy.get("role") or "")
                if role_s == "radial_capacitor":
                    st_copy["r_outer_mm"] = v_len
                elif role_s == "t_stub_capacitor":
                    st_copy["l_patch_mm"] = v_len
                elif role_s == "loop_inductor":
                    st_copy["d_out_mm"] = v_len
                if gaps and len(gaps) == len(out["stages"]):
                    st_copy["gap_mm"] = round(float(gaps[s_idx]), 4)
                synced_stages.append(st_copy)
            else:
                synced_stages.append(st_raw)
        out["stages"] = synced_stages
    # For open-loop, clear scalar open_loop_side_mm so microstrip_3d uses per-resonator strip_lengths_mm[i]!
    if kind == "microstrip_open_loop":
        out["open_loop_side_mm"] = None
    if gaps:
        out["gaps_mm"] = gaps
    return out, var_map
