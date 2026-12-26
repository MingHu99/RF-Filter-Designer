"""Decoupled Two-Stage Full-Wave HFSS Auto-ASM Engine for Planar Microstrip & SIW Filters.

Supports all 6 non-coaxial filter kinds without bloating the coaxial Auto-ASM engine:
  * ``siw_cavity`` (Rectangular TE101 / Circular TM010 / Hexagonal; Inline, Folded CQ, Triplet CT;
    Microstrip Taper, GCPW Taper, Coaxial Probe; positive cross_iris & capacitive cross_slot)
  * ``microstrip_hairpin``
  * ``microstrip_coupled_line``
  * ``microstrip_open_loop`` (per-resonator side-length tuning + CQ/CT cross-coupling gap)
  * ``microstrip_interdigital``
  * ``microstrip_stepped_lpf`` (full 0.05*fc..2.5*fc sweep + composite RL/cutoff/stopband coordinate opt)

Key engineering guarantees:
  1. Shared single-slot COM lock across coaxial & planar managers + shared AEDT Python resolver.
  2. Full off-diagonal symmetry check (including cross-couplings).
  3. Exact chord-overlap circular SIW, centered folded_cq (with synced cross_slot coordinates),
     and triplet_ct relayouts.
  4. Two-stage SIW fidelity escalation (EqWall -> Discrete Metalized Vias with old EqWall deletion).
  5. Guaranteed ``.aedt`` project rollback to ``x_best`` + ``prune_non_nominal()`` + disk persistence
     (``planar_asm_state.json``) + FastAPI-free ``bridge_em.model_factory`` CAD construction.
"""

from __future__ import annotations

import copy
import html
import json
import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.runtime_paths import ensure_bundle_root_on_sys_path, get_aedt_worker_script

_PROJECT_ROOT = ensure_bundle_root_on_sys_path()

from app.core.asm_math import (
    TrustRegionState,
    compute_adjoint_coarse_jacobian,
    compute_default_safety_margins,
    compute_osm_target_shift,
    compute_yield_centering_shift,
    evaluate_tolerance_margin_report,
    extract_asm_coupling_matrix_adaptive,
    solve_margin_barrier_lm_step,
    solve_trust_region_lm_step,
    update_sparse_scaled_broyden,
    update_trust_region_state,
)
from app.core.matrix import CouplingMatrix
from app.services.com_slot import release_com_slot, resolve_aedt_python, try_acquire_com_slot
from app.services.eviction import prune_terminal_dict
from app.services.hfss_auto_asm import (
    AedtWorkerProtocol,
    PersistentAedtWorker,
    _load_and_group_adjoint_derivatives,
)
from app.services.touchstone import parse_touchstone_s2p_string
from bridge_em.hfss_storage import (
    acquire_job_lease,
    get_hfss_jobs_root,
    prune_hfss_jobs,
    release_job_lease,
    touch_job_lease,
    write_json_atomic,
)


def build_native_planar_or_siw_hfss_script(*args: Any, **kwargs: Any) -> str:
    from bridge_em.hfss_planar_siw import build_native_planar_or_siw_hfss_script as _fn

    return _fn(*args, **kwargs)


def build_model_from_payload(*args: Any, **kwargs: Any) -> Any:
    from bridge_em.model_factory import build_model_from_payload as _fn

    return _fn(*args, **kwargs)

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
        tap_base = float(payload.get("tap_offset_mm") or payload.get("tap_offset_in_mm") or payload.get("tap_offset_out_mm") or 0.5)
        tap_in0 = float(payload.get("tap_offset_in_mm") if payload.get("tap_offset_in_mm") is not None else tap_base)
        tap_out0 = float(payload.get("tap_offset_out_mm") if payload.get("tap_offset_out_mm") is not None else tap_base)

        def _tap_upper(t0: float, len_end: float) -> float:
            if kind == "microstrip_open_loop":
                w0 = float((payload.get("strip_widths_mm") or [1.0])[0])
                feed_w = float(payload.get("feed_width_mm", w0))
                side0 = float(
                    max(3.5 * w0, 0.25 * (len_end + float(payload.get("open_loop_gap_mm", 0.4))) + w0)
                )
                return max(t0, max(0.25, 0.5 * side0 - 0.5 * feed_w - 0.15 * w0))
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

        if use_sym:
            tap0 = 0.5 * (tap_in0 + tap_out0)
            tap_hi = _tap_upper(tap0, lengths[0])
            plan.append(
                PlanarAsmVarSpec(
                    name="tap_offset",
                    kind="tap_offset",
                    indices=(0, 1),
                    init_val=tap0,
                    lo=min(tap0, max(0.15, 0.35 * tap0)),
                    hi=tap_hi,
                    max_step=max(0.06, 0.12 * tap0),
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
                    lo=min(tap_in0, max(0.15, 0.35 * tap_in0)),
                    hi=_tap_upper(tap_in0, lengths[0]),
                    max_step=max(0.06, 0.12 * tap_in0),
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
                    lo=min(tap_out0, max(0.15, 0.35 * tap_out0)),
                    hi=_tap_upper(tap_out0, lengths[-1]),
                    max_step=max(0.06, 0.12 * tap_out0),
                    cm_pairs=((n, n + 1),),
                    expected_sign=+1.0,
                )
            )

    if kind == "microstrip_open_loop" and payload.get("cross_coupling_gap_mm") is not None:
        cg0 = float(payload["cross_coupling_gap_mm"])
        best_cc = (1, n)
        best_mag = 0.0
        for r in range(1, n + 1):
            for c in range(r + 2, n + 1):
                if abs(mat[r, c]) > best_mag:
                    best_mag = abs(mat[r, c])
                    best_cc = (r, c)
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
                t_other = float(out.get("tap_offset_out_mm") or out.get("tap_offset_mm") or clamped)
                out["tap_offset_mm"] = round(0.5 * (clamped + t_other), 4)
            elif 1 in spec.indices:
                out["tap_offset_out_mm"] = clamped
                t_other = float(out.get("tap_offset_in_mm") or out.get("tap_offset_mm") or clamped)
                out["tap_offset_mm"] = round(0.5 * (t_other + clamped), 4)
            else:
                out["tap_offset_mm"] = clamped
                out["tap_offset_in_mm"] = clamped
                out["tap_offset_out_mm"] = clamped
        elif spec.kind == "cross_gap":
            out["cross_coupling_gap_mm"] = clamped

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


def extract_coarse_target_vector(
    cm_mat: np.ndarray,
    plan: list[PlanarAsmVarSpec],
    ref_mat: np.ndarray | None = None,
) -> np.ndarray:
    """Extract the coarse coupling-matrix vector corresponding 1-to-1 with ``plan``.

    When ``ref_mat`` is provided, off-diagonal couplings are projected along the target
    polarity ``sign(ref_mat[r, c]) * cm_mat[r, c]`` so a sign-flipped parasitic cross-coupling
    produces a negative value (driving ASM toward stronger target-polarity coupling) rather
    than erroneously reversing direction via ``abs()``.
    """
    arr = np.asarray(cm_mat, dtype=np.float64)
    ref_arr = np.asarray(ref_mat, dtype=np.float64) if ref_mat is not None else None
    vals: list[float] = []
    for spec in plan:
        if not spec.cm_pairs:
            vals.append(0.0)
            continue
        samples = []
        for r, c in spec.cm_pairs:
            if r == c:
                samples.append(float(arr[r, c]))
            elif ref_arr is not None and r < ref_arr.shape[0] and c < ref_arr.shape[1]:
                sgn = 1.0 if float(ref_arr[r, c]) >= 0.0 else -1.0
                samples.append(sgn * float(arr[r, c]))
            else:
                samples.append(abs(float(arr[r, c])))
        vals.append(float(np.mean(samples)))
    return np.asarray(vals, dtype=np.float64)


def build_planar_interaction_mask(plan: list[PlanarAsmVarSpec], order: int) -> np.ndarray:
    """Build physical locality sparsity mask S[r, c] for planar/SIW Schubert Sparse Broyden."""
    m = len(plan)
    if m == 0:
        return np.zeros((0, 0), dtype=bool)
    footprints: list[set[int]] = []
    for spec in plan:
        res: set[int] = set()
        for r, c in spec.cm_pairs:
            if 1 <= r <= order:
                res.add(r)
            if 1 <= c <= order:
                res.add(c)
        if not res:
            res.update(range(1, order + 1))
        footprints.append(res)
    mask = np.eye(m, dtype=bool)
    for r in range(m):
        for c in range(m):
            if footprints[r] & footprints[c]:
                mask[r, c] = True
    return mask


def build_initial_jacobian(
    plan: list[PlanarAsmVarSpec],
    x_c_star: np.ndarray,
    *,
    fbw: float,
    filter_kind: str = "",
) -> np.ndarray:
    """Build a physics-calibrated initial Jacobian B0 = d(x_c)/d(x_mm) with off-diagonal loading priors."""
    m = len(plan)
    B = np.zeros((m, m), dtype=np.float64)
    eff_fbw = max(0.005, float(fbw))
    # Waveguide TE10 cavities have dispersion factor (lambda_0 / lambda_g)^2 ~ 0.45..0.65;
    # square TE101 SIW cavities share resonance equally across width & length (factor ~0.5..0.85).
    len_disp_factor = (
        0.55
        if filter_kind == "waveguide_iris"
        else 0.85
        if filter_kind == "siw_cavity"
        else 1.0
    )

    row_diag_cavs: dict[int, list[int]] = {}
    for i, spec in enumerate(plan):
        x0 = max(0.15, float(spec.init_val))
        t_val = abs(float(x_c_star[i]))
        if spec.kind in ("cav_dim", "res_len", "sec_len"):
            sens = (1.7 * len_disp_factor) / (x0 * eff_fbw)
            B[i, i] = spec.expected_sign * max(0.25, min(25.0, sens))
            cavs = [r for r, c in spec.cm_pairs if r == c and r >= 1]
            if cavs:
                row_diag_cavs[i] = cavs
        elif spec.kind in ("iris_w", "cross_iris_w", "io_iris_w"):
            sens = 2.4 * max(0.35, t_val) / x0
            B[i, i] = spec.expected_sign * max(0.15, min(15.0, sens))
        elif spec.kind in ("gap", "cross_gap"):
            sens = 1.6 * max(0.30, t_val) / x0
            B[i, i] = spec.expected_sign * max(0.20, min(20.0, sens))
        else:
            sens = 1.2 * max(0.30, t_val) / x0
            B[i, i] = spec.expected_sign * max(0.15, min(15.0, sens))

    # Populate exact mean-derivative off-diagonal loading onto resonator rows (handles symmetric pairing)
    for col, spec in enumerate(plan):
        x0 = max(0.15, float(spec.init_val))
        if spec.kind in ("iris_w", "cross_iris_w", "io_iris_w"):
            loading = min(1.2, 0.0065 / (eff_fbw * x0))
        elif spec.kind in ("gap", "cross_gap"):
            loading = -min(1.0, 0.0032 / (eff_fbw * x0))
        else:
            continue

        # Deduplicate physical coupling apertures controlled by column `col`
        unique_pairs = {(min(r, c), max(r, c)) for r, c in spec.cm_pairs}
        for row, diag_cavs in row_diag_cavs.items():
            if row == col:
                continue
            # Derivative of mean(M_{k,k} for k in diag_cavs) wrt column `col`
            total_touches = sum(
                1 for cav in diag_cavs for pair in unique_pairs if cav in pair
            )
            if total_touches > 0:
                B[row, col] += (total_touches / len(diag_cavs)) * loading
    return B


def evaluate_passband_metrics(
    freq_mhz: np.ndarray,
    s11: np.ndarray,
    s21: np.ndarray,
    *,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    is_lowpass: bool = False,
) -> tuple[float, float]:
    """Compute worst in-band return loss (dB, positive) and worst in-band insertion loss (dB, positive)."""
    if is_lowpass:
        mask = (freq_mhz >= 0.05 * center_freq_mhz) & (freq_mhz <= 0.92 * center_freq_mhz)
    else:
        f_lo = center_freq_mhz - 0.5 * bandwidth_mhz
        f_hi = center_freq_mhz + 0.5 * bandwidth_mhz
        mask = (freq_mhz >= f_lo) & (freq_mhz <= f_hi)
    if not np.any(mask):
        mask = np.ones_like(freq_mhz, dtype=bool)
    s11_mag = np.maximum(np.abs(s11[mask]), 1e-12)
    s21_mag = np.maximum(np.abs(s21[mask]), 1e-12)
    rl_db = float(-20.0 * np.log10(np.max(s11_mag)))
    il_db = float(-20.0 * np.log10(np.min(s21_mag)))
    return rl_db, il_db


def evaluate_lpf_composite_residual(
    freq_mhz: np.ndarray,
    s11: np.ndarray,
    s21: np.ndarray,
    *,
    cutoff_mhz: float,
    target_rl_db: float,
) -> tuple[float, float]:
    """Evaluate LPF composite cost (RL deficit + 3 dB cutoff alignment + 2*fc stopband) and f_3dB."""
    rl_db, _ = evaluate_passband_metrics(
        freq_mhz, s11, s21, center_freq_mhz=cutoff_mhz, bandwidth_mhz=cutoff_mhz, is_lowpass=True
    )
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-12))
    # Locate -3 dB cutoff frequency
    below = np.where(s21_db <= -3.0)[0]
    f_3db = float(freq_mhz[below[0]]) if below.size > 0 else float(freq_mhz[-1])
    fc_err = abs(f_3db - cutoff_mhz) / max(1.0, cutoff_mhz)
    rl_pen = max(0.0, float(target_rl_db) - rl_db) / max(1.0, float(target_rl_db))
    # Stopband check at >= 1.8 * fc (target >= 20 dB rejection)
    sb_mask = freq_mhz >= 1.8 * cutoff_mhz
    sb_pen = 0.0
    if np.any(sb_mask):
        worst_sb_rej = float(-np.max(s21_db[sb_mask]))
        sb_pen = max(0.0, 20.0 - worst_sb_rej) / 20.0
    return float(rl_pen + 1.8 * fc_err + 0.6 * sb_pen), f_3db


def detect_oof_frequency_shift_scale(
    freq_mhz: np.ndarray,
    s21: np.ndarray,
    *,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    threshold_bw_ratio: float = 0.65,
    s11: np.ndarray | None = None,
) -> tuple[bool, float, float]:
    """Detect an Out-Of-Frame (OOF) passband center-frequency drift before CME extraction.

    Returns ``(is_oof, length_scale_factor, measured_center_mhz)``.
    Because cavity/resonator frequency scales inversely with length (f0 ~ 1/L),
    multiplying resonator dimensions by ``f_meas / f_target`` pulls the passband back in-band.
    """
    f = np.asarray(freq_mhz, dtype=np.float64)
    s21_mag = np.maximum(np.abs(np.asarray(s21, dtype=np.complex128)), 1e-12)
    if f.size < 5:
        return False, 1.0, float(center_freq_mhz)
    s21_db = 20.0 * np.log10(s21_mag)
    peak_idx = int(np.argmax(s21_db))
    peak_db = float(s21_db[peak_idx])
    if peak_db <= -28.0:
        # Deeply out-of-band / strongly detuned passband: use S11 return-loss dip or
        # reflection group-delay peak (or sloped sweep-edge S21) instead of blindly reporting in-band!
        f_est: float | None = None
        if s11 is not None and len(s11) == f.size:
            s11_c = np.asarray(s11, dtype=np.complex128)
            s11_db = 20.0 * np.log10(np.maximum(np.abs(s11_c), 1e-12))
            dip_idx = int(np.argmin(s11_db))
            if float(s11_db[dip_idx]) < min(-2.0, float(np.median(s11_db)) - 2.0):
                f_est = float(f[dip_idx])
            else:
                ph = np.unwrap(np.angle(s11_c))
                df = np.maximum(np.diff(f), 1e-9)
                gd = -np.diff(ph) / (2.0 * math.pi * df)
                if gd.size >= 3:
                    gd_idx = int(np.argmax(gd))
                    if float(gd[gd_idx]) > 2.5 * float(np.median(np.abs(gd)) + 1e-9):
                        f_est = float(0.5 * (f[gd_idx] + f[gd_idx + 1]))
        if f_est is None and (float(peak_db - np.min(s21_db)) >= 3.0):
            f_est = float(f[peak_idx])
        if f_est is None:
            return False, 1.0, float(center_freq_mhz)
        scale = float(np.clip(f_est / max(1e-6, float(center_freq_mhz)), 0.82, 1.22))
        if abs(f_est - float(center_freq_mhz)) > float(threshold_bw_ratio) * max(1e-6, float(bandwidth_mhz)):
            return True, scale, f_est
        return False, 1.0, f_est

    # Compute contiguous -6 dB passband centroid strictly around peak_idx (immune to out-of-band spurious lobes!)
    thresh_db = peak_db - 6.0
    left_idx = peak_idx
    while left_idx > 0 and s21_db[left_idx - 1] >= thresh_db:
        left_idx -= 1
    right_idx = peak_idx
    while right_idx < f.size - 1 and s21_db[right_idx + 1] >= thresh_db:
        right_idx += 1
    f_meas = float(0.5 * (f[left_idx] + f[right_idx]))

    drift_mhz = abs(f_meas - float(center_freq_mhz))
    if drift_mhz > float(threshold_bw_ratio) * max(1e-6, float(bandwidth_mhz)):
        scale = float(np.clip(f_meas / max(1e-6, float(center_freq_mhz)), 0.82, 1.22))
        return True, scale, f_meas
    return False, 1.0, f_meas


def compute_oof_rescue_step(
    x_cur: np.ndarray,
    plan: list[PlanarAsmVarSpec],
    scale: float,
) -> np.ndarray:
    """Compute a uniform resonator/cavity dimension rescue step for OOF center-frequency recovery."""
    dx = np.zeros(len(plan), dtype=np.float64)
    for i, spec in enumerate(plan):
        if spec.kind in ("cav_dim", "res_len"):
            raw = float(x_cur[i]) * (float(scale) - 1.0)
            lim = 2.0 * max(1e-4, float(spec.max_step))
            dx[i] = float(np.clip(raw, -lim, lim))
    return dx


def should_update_broyden_jacobian(
    *,
    step_norm: float,
    cme_fit_rmse_prev: float,
    cme_fit_rmse_cand: float,
    max_cme_rmse: float = 0.18,
) -> bool:
    """Quality gate preventing noisy or OOF CME extractions from poisoning the Broyden Jacobian."""
    if not math.isfinite(step_norm) or step_norm <= 1e-5:
        return False
    if not (math.isfinite(cme_fit_rmse_prev) and math.isfinite(cme_fit_rmse_cand)):
        return False
    return cme_fit_rmse_prev <= max_cme_rmse and cme_fit_rmse_cand <= max_cme_rmse


class PlanarAutoAsmManager:
    """Thread-safe lifecycle manager for isolated Planar / SIW HFSS Auto-ASM jobs."""

    def __init__(self, exports_root: Path | None = None) -> None:
        self.exports_root = exports_root or get_hfss_jobs_root()
        self._lock = threading.Lock()
        self._jobs: dict[str, PlanarAsmJobState] = {}
        self._active_job_id: str | None = None
        self._active_worker: AedtWorkerProtocol | None = None
        self._active_thread: threading.Thread | None = None
        self._shutting_down = False

    def snapshot_recent_jobs(self, limit: int = 10) -> list[dict[str, Any]]:
        """Thread-safe snapshot of recent Planar/SIW Auto-ASM job summaries for diagnostics."""
        with self._lock:
            items = list(self._jobs.values())[-max(1, int(limit)) :]
            return [
                {
                    "job_id": j.job_id,
                    "filter_kind": j.filter_kind,
                    "status": j.status,
                    "current_iter": j.current_iter,
                    "best_rl_db": j.best_rl_db,
                }
                for j in items
            ]

    def shutdown(self) -> None:
        with self._lock:
            self._shutting_down = True
            for st in self._jobs.values():
                st.stop_event.set()
            w = self._active_worker
            t = self._active_thread
        if w is not None:
            try:
                w.close()
            except Exception:
                pass
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=5.0)

    def _load_disk_state(self, job_id: str) -> dict[str, Any] | None:
        if not job_id or "/" in job_id or "\\" in job_id or ".." in job_id:
            return None
        state_file = (self.exports_root / job_id / "planar_asm_state.json").resolve()
        if state_file.parent.parent != self.exports_root.resolve() or not state_file.is_file():
            return None
        try:
            data = json.loads(state_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def has_job(self, job_id: str) -> bool:
        with self._lock:
            if job_id in self._jobs:
                return True
        return self._load_disk_state(job_id) is not None

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            st = self._jobs.get(job_id)
            if st is not None:
                return st.to_dict()
        disk = self._load_disk_state(job_id)
        if disk is not None:
            return disk
        raise ValueError(f"Planar Auto-ASM job '{job_id}' not found.")

    def stop_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            st = self._jobs.get(job_id)
            if st is None:
                raise ValueError(f"Planar Auto-ASM job '{job_id}' not found or no longer active.")
            st.stop_event.set()
            if st.status in ("queued", "running"):
                st.message = "已收到停止请求，正在等待当前求解完成并回滚至最优尺寸..."
                st.updated_at = time.time()
            return st.to_dict()

    def resume_job(
        self,
        job_id: str,
        *,
        max_iterations: int | None = None,
        target_rl_db: float | None = None,
        worker_factory: Callable[[Path], AedtWorkerProtocol] | None = None,
    ) -> dict[str, Any]:
        """Warm-start a new Planar / SIW / Waveguide Auto-ASM job from a prior job's best design."""
        if not job_id or "/" in job_id or "\\" in job_id or ".." in job_id:
            raise ValueError(f"Invalid job_id: {job_id!r}")
        prev_state = self.get_job(job_id)
        if prev_state.get("status") in ("queued", "running"):
            raise ValueError(f"任务 {job_id} 仍在运行中，请先停止或等待其结束后再断点续跑。")
        req_file = (self.exports_root / job_id / "planar_asm_request.json").resolve()
        if req_file.parent.parent != self.exports_root.resolve() or not req_file.is_file():
            raise ValueError(
                f"任务 {job_id} 缺少 planar_asm_request.json（可能由旧版本生成），无法自动热启动续跑。"
            )
        prev_req = json.loads(req_file.read_text(encoding="utf-8"))
        best_payload = prev_state.get("best_payload")
        warm_payload = copy.deepcopy(best_payload if isinstance(best_payload, dict) and best_payload else prev_req["payload"])
        eff_iters = int(max_iterations if max_iterations is not None else prev_req.get("max_iterations", 8))
        eff_rl = float(target_rl_db if target_rl_db is not None else prev_req.get("target_rl_db", 20.0))
        return self.start_job(
            payload=warm_payload,
            target_matrix=np.asarray(prev_req["target_matrix"], dtype=np.float64),
            topology=str(prev_req.get("topology", "inline")),
            center_freq_mhz=float(prev_req["center_freq_mhz"]),
            bandwidth_mhz=float(prev_req["bandwidth_mhz"]),
            target_rl_db=eff_rl,
            max_iterations=eff_iters,
            two_stage_siw=bool(prev_req.get("two_stage_siw", True)),
            snap_grid_mm=float(prev_req.get("snap_grid_mm", 0.01)),
            aedt_version=prev_req.get("aedt_version"),
            aedt_exe_path=prev_req.get("aedt_exe_path"),
            auto_writeback_project_id=prev_req.get("auto_writeback_project_id"),
            show_gui=bool(prev_req.get("show_gui", False)),
            use_adjoint_derivatives=bool(prev_req.get("use_adjoint_derivatives", False)),
            enable_margin_barrier=bool(prev_req.get("enable_margin_barrier", True)),
            enable_design_centering=bool(prev_req.get("enable_design_centering", False)),
            cnc_tolerance_mm=float(prev_req.get("cnc_tolerance_mm", 0.015)),
            worker_factory=worker_factory,
        )

    def start_job(
        self,
        *,
        payload: dict[str, Any],
        target_matrix: np.ndarray,
        topology: str,
        center_freq_mhz: float,
        bandwidth_mhz: float,
        target_rl_db: float = 20.0,
        max_iterations: int = 8,
        two_stage_siw: bool = True,
        snap_grid_mm: float = 0.01,
        aedt_version: str | None = None,
        aedt_exe_path: str | None = None,
        auto_writeback_project_id: str | None = None,
        show_gui: bool = False,
        use_adjoint_derivatives: bool = False,
        enable_margin_barrier: bool = True,
        enable_design_centering: bool = False,
        cnc_tolerance_mm: float = 0.015,
        worker_factory: Callable[[Path], AedtWorkerProtocol] | None = None,
    ) -> dict[str, Any]:
        kind = str(payload.get("filter_kind", ""))
        if kind not in PLANAR_SIW_KINDS:
            raise ValueError(f"PlanarAutoAsmManager only supports {sorted(PLANAR_SIW_KINDS)}, got {kind!r}.")

        mat = np.asarray(target_matrix, dtype=np.float64)
        cm_target = CouplingMatrix.from_array(mat, topology or "custom")
        n = cm_target.order
        plan = build_planar_asm_var_plan(payload, mat)
        if not plan:
            raise ValueError(f"No tunable variables discovered for {kind}.")

        aedt_py: Path | None = None
        if worker_factory is None:
            aedt_py = resolve_aedt_python(
                aedt_version=aedt_version,
                aedt_exe_path=aedt_exe_path,
            )

        job_id = f"pasm_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        with self._lock:
            if self._shutting_down:
                raise ValueError("后端正在关闭，无法启动新的平面/SIW Auto-ASM 任务。")
            if self._active_job_id is not None:
                prev = self._jobs.get(self._active_job_id)
                if prev is not None and prev.status in ("queued", "running"):
                    raise ValueError(f"已有运行中的平面/SIW Auto-ASM 任务 ({self._active_job_id})，请等待完成或先停止。")
            holder_id = try_acquire_com_slot(job_id)
            if holder_id is not None:
                raise ValueError(f"已有 Auto-ASM 任务 ({holder_id}) 正在占用 HFSS COM 引擎，请等待完成或先停止。")
            self._active_job_id = job_id

        started_thread = False
        lease_acquired = False
        job_dir: Path | None = None
        try:
            job_dir = (self.exports_root / job_id).resolve()
            job_dir.mkdir(parents=True, exist_ok=True)
            acquire_job_lease(job_dir, kind="planar_auto_asm", job_id=job_id)
            lease_acquired = True
            try:
                prune_hfss_jobs(keep_asm_sessions=5, base_dir=self.exports_root)
            except Exception:
                pass

            eff_two_stage = bool(two_stage_siw and kind == "siw_cavity")
            st = PlanarAsmJobState(
                job_id=job_id,
                job_dir=job_dir,
                filter_kind=kind,
                order=n,
                target_rl_db=float(target_rl_db),
                max_iterations=int(max_iterations),
                two_stage_siw=eff_two_stage,
                snap_grid_mm=float(snap_grid_mm),
                active_vars=[v.name for v in plan],
                project_path=str(job_dir / f"RF_{kind}_N{n}_AutoASM.aedt"),
                status="running",
                stage="stage1_eqwall" if eff_two_stage else "planar_fine",
            )
            write_json_atomic(job_dir / "planar_asm_state.json", st.to_dict())

            base_payload = copy.deepcopy(payload)
            write_json_atomic(
                job_dir / "planar_asm_request.json",
                {
                    "payload": base_payload,
                    "target_matrix": mat.tolist(),
                    "topology": topology,
                    "center_freq_mhz": float(center_freq_mhz),
                    "bandwidth_mhz": float(bandwidth_mhz),
                    "target_rl_db": float(target_rl_db),
                    "max_iterations": int(max_iterations),
                    "two_stage_siw": bool(two_stage_siw),
                    "snap_grid_mm": float(snap_grid_mm),
                    "aedt_version": aedt_version,
                    "aedt_exe_path": aedt_exe_path,
                    "auto_writeback_project_id": auto_writeback_project_id,
                    "show_gui": bool(show_gui),
                    "use_adjoint_derivatives": bool(use_adjoint_derivatives),
                    "enable_margin_barrier": bool(enable_margin_barrier),
                    "enable_design_centering": bool(enable_design_centering),
                    "cnc_tolerance_mm": float(cnc_tolerance_mm),
                },
            )
            is_lpf = kind in ("microstrip_stepped_lpf", "microstrip_radial_stub", "microstrip_spiral_lc")
            f0_ghz = float(center_freq_mhz) / 1000.0
            fbw = max(0.005, float(bandwidth_mhz) / max(1.0, float(center_freq_mhz)))
            x_c_star = extract_coarse_target_vector(mat, plan, ref_mat=mat)
            lo_vec = np.array([v.lo for v in plan], dtype=np.float64)
            hi_vec = np.array([v.hi for v in plan], dtype=np.float64)
            max_step_vec = np.array([v.max_step for v in plan], dtype=np.float64)
            plan_names = [v.name for v in plan]
            plan_kinds = [v.kind for v in plan]
            plan_indices = [v.indices for v in plan]
            plan_cm_pairs = [v.cm_pairs for v in plan]
            planar_sym = is_matrix_symmetric(mat)
            margin_lo, margin_hi = compute_default_safety_margins(plan_kinds, lo_vec, hi_vec)
            tol_mm = max(1e-4, float(cnc_tolerance_mm))
            adjoint_zero_deriv_state = {"disabled": False}

            def _write_build_script(
                cur_payload: dict[str, Any],
                var_map: dict[str, float],
                *,
                design_suffix: str,
                max_delta_s: float,
                max_passes: int,
                script_name: str,
            ) -> tuple[Path, str]:
                dname = f"RF_Filter_{kind}_N{n}_{design_suffix}"
                if kind == "waveguide_iris":
                    from bridge_em.waveguide_3d import WaveguideIris3DParams, build_native_waveguide_hfss_script

                    raw_ci = cur_payload.get("cross_iris") or []
                    ci_tuple = tuple(
                        (int(item[0]), int(item[1]), float(item[2]))
                        for item in raw_ci
                        if isinstance(item, (list, tuple)) and len(item) >= 3
                    )
                    raw_neg = cur_payload.get("negative_cross_pairs") or []
                    neg_tuple = tuple(
                        (int(pair[0]), int(pair[1]))
                        for pair in raw_neg
                        if isinstance(pair, (list, tuple)) and len(pair) >= 2
                    )
                    wg_p = WaveguideIris3DParams(
                        order=n,
                        band_name=str(cur_payload.get("band_name") or "WR-90"),
                        a_mm=float(cur_payload.get("a_mm") or 22.86),
                        b_mm=float(cur_payload.get("b_mm") or 10.16),
                        cavity_lengths_mm=tuple(float(v) for v in (cur_payload.get("cavity_lengths_mm") or [15.0] * n)),
                        iris_widths_mm=tuple(float(v) for v in (cur_payload.get("iris_widths_mm") or [10.0] * (n + 1))),
                        iris_thickness_mm=float(cur_payload.get("iris_thickness_mm") or 2.0),
                        wall_thickness_mm=float(cur_payload.get("wall_thickness_mm") or 2.0),
                        port_stub_length_mm=float(cur_payload.get("port_stub_length_mm") or 10.0),
                        housing_material=str(cur_payload.get("housing_material") or "silver"),
                        cross_iris=ci_tuple,
                        negative_cross_pairs=neg_tuple,
                    )
                    script_text = build_native_waveguide_hfss_script(
                        wg_p,
                        center_freq_mhz=center_freq_mhz,
                        bandwidth_mhz=bandwidth_mhz,
                        project_path=str(st.project_path),
                        s2p_path=str(job_dir / "latest.s2p"),
                        design_name=dname,
                        max_delta_s=max_delta_s,
                        max_passes=max_passes,
                        sweep_points=201,
                        run_simulation=False,
                    )
                else:
                    model = build_model_from_payload(cur_payload)
                    d_vars = {k: f"{v:.4f}mm" for k, v in var_map.items()}
                    fs_ghz = max(0.05, round(0.05 * f0_ghz, 4)) if is_lpf else None
                    fe_ghz = round(2.5 * f0_ghz, 4) if is_lpf else None
                    script_text = build_native_planar_or_siw_hfss_script(
                        model,
                        project_path=str(st.project_path),
                        s2p_out_path=str(job_dir / "latest.s2p"),
                        center_freq_mhz=center_freq_mhz,
                        bandwidth_mhz=bandwidth_mhz,
                        max_delta_s=max_delta_s,
                        max_passes=max_passes,
                        sweep_points=201,
                        f_start_ghz=fs_ghz,
                        f_stop_ghz=fe_ghz,
                        design_suffix=design_suffix,
                        waveport_deembed=True,
                        run_simulation=False,
                        attach_existing=False,
                        design_variables=d_vars,
                    )
                script_path = job_dir / script_name
                script_path.write_text(script_text, encoding="utf-8")
                return script_path, dname

            def _evaluate_point(
                worker: AedtWorkerProtocol,
                x_vec: np.ndarray,
                *,
                iter_idx: int,
                stage_label: str,
                eq_wall: bool | None,
                max_delta_s: float,
                max_passes: int,
                is_first: bool,
                delete_prev: bool = True,
            ) -> tuple[
                dict[str, Any],
                dict[str, float],
                float,
                float,
                float,
                np.ndarray,
                dict[str, list[float]],
                str,
                float,
                float,
                float,
                tuple[bool, float, float],
                dict[str, Any],
            ]:
                t_ev = time.time()
                cur_payload, var_map = apply_planar_asm_vector(
                    base_payload,
                    plan,
                    x_vec,
                    snap_grid_mm=snap_grid_mm,
                    equivalent_wall_mode=eq_wall,
                )
                suffix = "ASM_EqWall" if eq_wall else "ASM_Full"
                script_path, dname = _write_build_script(
                    cur_payload,
                    var_map,
                    design_suffix=suffix,
                    max_delta_s=max_delta_s,
                    max_passes=max_passes,
                    script_name=f"build_iter_{iter_idx}_{stage_label}.py",
                )
                if is_first:
                    worker.init_project(
                        project_path=str(st.project_path),
                        build_script_path=str(script_path),
                        half_symmetry=False,
                        even_name="",
                        odd_name="",
                        full_name=dname,
                    )
                else:
                    worker.rebuild_stage(
                        build_script_path=str(script_path),
                        half_symmetry=False,
                        even_name="",
                        odd_name="",
                        full_name=dname,
                        delete_previous_designs=delete_prev,
                    )

                s2p_path = str(job_dir / f"iter_{iter_idx}_{stage_label}.s2p")
                deriv_out_path = str(job_dir / f"iter_{iter_idx}_{stage_label}_derivs.json")
                if use_adjoint_derivatives and not is_lpf and not adjoint_zero_deriv_state["disabled"]:
                    try:
                        solve_res = worker.solve(
                            variables={},
                            s2p_out=s2p_path,
                            max_delta_s=max_delta_s,
                            max_passes=max_passes,
                            compute_derivatives=True,
                            derivative_vars=list(var_map.keys()),
                            derivatives_out=deriv_out_path,
                        )
                    except TypeError:
                        solve_res = worker.solve(
                            variables={},
                            s2p_out=s2p_path,
                            max_delta_s=max_delta_s,
                            max_passes=max_passes,
                        )
                else:
                    solve_res = worker.solve(
                        variables={},
                        s2p_out=s2p_path,
                        max_delta_s=max_delta_s,
                        max_passes=max_passes,
                    )
                if not isinstance(solve_res, dict):
                    solve_res = {}
                touch_job_lease(job_dir)
                s2p_txt = Path(s2p_path).read_text(encoding="utf-8", errors="ignore")
                ts = parse_touchstone_s2p_string(s2p_txt)
                freq_mhz = np.asarray(ts.freq_mhz, dtype=np.float64)
                s11 = np.asarray(ts.s11, dtype=np.complex128)
                s21 = np.asarray(ts.s21, dtype=np.complex128)
                s22 = np.asarray(ts.s22, dtype=np.complex128)
                rl_db, il_db = evaluate_passband_metrics(
                    freq_mhz,
                    s11,
                    s21,
                    center_freq_mhz=center_freq_mhz,
                    bandwidth_mhz=bandwidth_mhz,
                    is_lowpass=is_lpf,
                )
                s_params_dict = {
                    "freq_mhz": [round(float(f), 3) for f in freq_mhz],
                    "s11_db": [round(float(20.0 * math.log10(max(abs(v), 1e-12))), 3) for v in s11],
                    "s21_db": [round(float(20.0 * math.log10(max(abs(v), 1e-12))), 3) for v in s21],
                }
                f_3db = float(center_freq_mhz)
                cme_fit_rmse = 0.0
                oof_info = (
                    (False, 1.0, float(center_freq_mhz))
                    if is_lpf
                    else detect_oof_frequency_shift_scale(
                        freq_mhz,
                        s21,
                        center_freq_mhz=center_freq_mhz,
                        bandwidth_mhz=bandwidth_mhz,
                        s11=s11,
                    )
                )
                eval_aux: dict[str, Any] = {
                    "freq_mhz": freq_mhz,
                    "solve_res": solve_res,
                    "cme_res": None,
                    "eff_ext_cm": None,
                    "disp_meta": None,
                }
                if is_lpf:
                    x_c = np.zeros(len(plan), dtype=np.float64)
                    residual, f_3db = evaluate_lpf_composite_residual(
                        freq_mhz,
                        s11,
                        s21,
                        cutoff_mhz=center_freq_mhz,
                        target_rl_db=target_rl_db,
                    )
                else:
                    eff_topo = (
                        topology
                        if topology
                        in ("inline", "folded", "cq", "ct", "cul_de_sac", "box", "extended_box", "custom")
                        else "folded"
                    )
                    cme_res, eff_ext_mat, disp_meta = extract_asm_coupling_matrix_adaptive(
                        freq_mhz=freq_mhz,
                        s11=s11,
                        s21=s21,
                        s22=s22,
                        center_freq_mhz=center_freq_mhz,
                        bandwidth_mhz=bandwidth_mhz,
                        order=n,
                        target_topology=eff_topo,
                        target_matrix=cm_target,
                    )
                    cme_fit_rmse = float(disp_meta["eff_rmse"])
                    x_c = extract_coarse_target_vector(eff_ext_mat, plan, ref_mat=mat)
                    residual = float(np.linalg.norm(x_c - x_c_star) / max(1e-6, np.linalg.norm(x_c_star)))
                    eval_aux["cme_res"] = cme_res
                    eval_aux["eff_ext_cm"] = CouplingMatrix.from_array(eff_ext_mat, eff_topo)
                    eval_aux["disp_meta"] = disp_meta
                return (
                    cur_payload,
                    var_map,
                    rl_db,
                    il_db,
                    residual,
                    x_c,
                    s_params_dict,
                    s2p_path,
                    time.time() - t_ev,
                    f_3db,
                    cme_fit_rmse,
                    oof_info,
                    eval_aux,
                )

            def _run_loop() -> None:
                worker: AedtWorkerProtocol | None = None
                final_status = "failed"
                final_message = "平面/SIW Auto-ASM 意外中断。"
                try:
                    if worker_factory is not None:
                        worker = worker_factory(job_dir)
                    else:
                        assert aedt_py is not None
                        worker_script = get_aedt_worker_script()
                        worker = PersistentAedtWorker(aedt_py, worker_script, job_dir, show_gui=show_gui)
                    with self._lock:
                        if self._shutting_down or st.stop_event.is_set():
                            final_status = "stopped"
                            final_message = "任务在启动前已停止。"
                            return
                        self._active_worker = worker

                    worker.start()

                    x_cur = np.array([v.init_val for v in plan], dtype=np.float64)
                    x_best = x_cur.copy()
                    x_last_built = x_cur.copy()
                    eq_last_built: bool | None = True if eff_two_stage else None
                    B = build_initial_jacobian(plan, x_c_star, fbw=fbw, filter_kind=kind)
                    diag_anchor = np.diag(B).copy()
                    planar_scales = np.maximum(0.01, 1.0 / np.maximum(np.abs(diag_anchor), 1e-3))
                    planar_mask = build_planar_interaction_mask(plan, n)
                    tr_state = TrustRegionState(trust_radius=1.0, lam=0.15)
                    # Skip Broyden only when mesh tightens significantly (e.g. fine stage 0.02 -> 0.01);
                    # Pass-0 uses 0.025 -> Iter-1 0.02 which is still coarse eqwall, so keep Iter-1 secant!
                    prev_delta_s: float = 0.02
                    lpf_coord_idx = 0
                    lpf_coord_dir = np.ones(len(plan), dtype=np.float64)
                    lpf_coord_flipped = np.zeros(len(plan), dtype=bool)
                    lpf_step_scale = 0.65

                    stage1_eq = True if eff_two_stage else None
                    stage1_budget = max(2, max_iterations - 2) if eff_two_stage else max_iterations
                    cur_stage = "stage1_eqwall" if eff_two_stage else "planar_fine"
                    in_stage2 = False
                    eval_count = 0
                    oof_rescues_used = 0

                    def _try_adjoint_jacobian_refresh(
                        b_cur: np.ndarray,
                        aux: dict[str, Any],
                        rmse_val: float,
                        oof_flag: bool,
                    ) -> tuple[np.ndarray, set[int]]:
                        if (
                            not use_adjoint_derivatives
                            or adjoint_zero_deriv_state["disabled"]
                            or is_lpf
                            or oof_flag
                            or rmse_val > 0.18
                            or aux.get("eff_ext_cm") is None
                            or aux.get("disp_meta") is None
                            or aux.get("cme_res") is None
                        ):
                            return b_cur, set()
                        grouped = _load_and_group_adjoint_derivatives(
                            aux["solve_res"], plan, aux["freq_mhz"], job_dir=job_dir
                        )
                        if not grouped:
                            return b_cur, set()
                        max_deriv_norm = 0.0
                        for d_item in grouped:
                            if not d_item:
                                continue
                            for key_d in ("ds11", "ds21", "ds22"):
                                arr_d = d_item.get(key_d)
                                if arr_d is not None:
                                    nrm_d = float(np.linalg.norm(np.asarray(arr_d, dtype=np.complex128)))
                                    if math.isfinite(nrm_d) and nrm_d > max_deriv_norm:
                                        max_deriv_norm = nrm_d
                        if max_deriv_norm < 1e-8:
                            # Baked non-parametric planar polygons produce identically zero HFSS sensitivity;
                            # disarm further adjoint solves and fall back cleanly to Broyden quasi-Newton.
                            adjoint_zero_deriv_state["disabled"] = True
                            st.used_adjoint_derivatives = False
                            st.message = (
                                "检测到伴随导数全为零（平面几何为烘焙多边形），已自动回退 Broyden 拟牛顿更新。"
                            )
                            st.updated_at = time.time()
                            return b_cur, set()
                        cme_obj = aux["cme_res"]
                        dmeta = aux["disp_meta"]
                        dp1, dt1, dp2, dt2 = dmeta.get("residual_port_phase", (0.0, 0.0, 0.0, 0.0))
                        tot_ph = (
                            float(cme_obj.port_phase.port1_phase_rad) + float(dp1),
                            float(cme_obj.port_phase.port1_slope_rad_per_omega) + float(dt1),
                            float(cme_obj.port_phase.port2_phase_rad) + float(dp2),
                            float(cme_obj.port_phase.port2_slope_rad_per_omega) + float(dt2),
                        )
                        b_adj, adj_meta = compute_adjoint_coarse_jacobian(
                            cm_extracted=aux["eff_ext_cm"],
                            freq_mhz=aux["freq_mhz"],
                            center_freq_mhz=center_freq_mhz,
                            bandwidth_mhz=bandwidth_mhz,
                            s_derivatives=grouped,
                            var_kinds=plan_kinds,
                            var_indices=plan_indices,
                            var_cm_pairs=plan_cm_pairs,
                            B_fallback=b_cur,
                            port_phase=tot_ph,
                            unloaded_q=dmeta["unloaded_q"],
                            m_slope=dmeta["m_slope_matrix"],
                            sparsity_mask=planar_mask,
                            diag_sign_anchor=diag_anchor,
                        )
                        if int(adj_meta.get("cols_updated", 0)) > 0:
                            st.used_adjoint_derivatives = True
                            return b_adj, {int(ci) for ci in adj_meta["updated_indices"]}
                        return b_cur, set()

                    def _compute_tol_report(b_cur: np.ndarray, aux: dict[str, Any]) -> dict[str, Any] | None:
                        if (
                            is_lpf
                            or aux.get("eff_ext_cm") is None
                            or aux.get("disp_meta") is None
                        ):
                            return None
                        dmeta = aux["disp_meta"]
                        return evaluate_tolerance_margin_report(
                            cm_extracted=aux["eff_ext_cm"],
                            B=b_cur,
                            var_names=plan_names,
                            var_kinds=plan_kinds,
                            var_indices=plan_indices,
                            var_cm_pairs=plan_cm_pairs,
                            freq_mhz=aux["freq_mhz"],
                            center_freq_mhz=center_freq_mhz,
                            bandwidth_mhz=bandwidth_mhz,
                            cnc_tolerance_mm=tol_mm,
                            target_rl_db=target_rl_db,
                            unloaded_q=dmeta["unloaded_q"],
                            m_slope=dmeta["m_slope_matrix"],
                            s11_fine_deemb=dmeta["deembedded_s11"],
                        )

                    centering_done = False
                    best_worst_case_rl = -1e9
                    active_target_xc = x_c_star.copy()

                    # Pass-0 evaluation
                    st.message = f"正在求解 Pass-0 初始模型 ({cur_stage})..."
                    st.updated_at = time.time()
                    (
                        cur_payload,
                        var_map,
                        rl_cur,
                        il_cur,
                        res_cur,
                        xc_cur,
                        sp_cur,
                        s2p_cur,
                        dt_s,
                        f3db_cur,
                        rmse_cur,
                        oof_cur,
                        aux_cur,
                    ) = _evaluate_point(
                        worker,
                        x_cur,
                        iter_idx=0,
                        stage_label=cur_stage,
                        eq_wall=stage1_eq,
                        max_delta_s=0.025 if eff_two_stage else 0.02,
                        max_passes=12,
                        is_first=True,
                    )
                    B, adj0 = _try_adjoint_jacobian_refresh(B, aux_cur, rmse_cur, oof_cur[0])
                    tol0 = _compute_tol_report(B, aux_cur)
                    if tol0 is not None:
                        st.tolerance_margin_report = tol0
                        best_worst_case_rl = float(tol0["worst_case_rl_db"])
                    x_last_built = x_cur.copy()
                    eq_last_built = stage1_eq
                    eval_count = 1
                    st.best_rl_db = rl_cur
                    st.best_il_db = il_cur
                    st.best_residual = res_cur
                    st.best_vars_mm = dict(var_map)
                    st.best_payload = copy.deepcopy(cur_payload)
                    st.best_s2p_path = s2p_cur
                    st.best_s_params = sp_cur
                    st.history.append(
                        PlanarAsmIterRecord(
                            iteration=0,
                            stage=cur_stage,
                            variables_mm=var_map,
                            inband_rl_db=rl_cur,
                            inband_il_db=il_cur,
                            cme_residual=res_cur,
                            step_norm_mm=0.0,
                            elapsed_s=dt_s,
                            accepted=True,
                            note="Pass-0 初始综合模型评估",
                            s2p_path=s2p_cur,
                            worst_case_rl_db=float(tol0["worst_case_rl_db"]) if tol0 else None,
                            adjoint_cols_updated=len(adj0),
                        )
                    )
                    write_json_atomic(job_dir / "planar_asm_state.json", st.to_dict())

                    terminal_status = "completed"
                    terminal_message = ""

                    for it in range(1, max_iterations + 1):
                        if st.stop_event.is_set() or self._shutting_down:
                            terminal_status = "stopped"
                            terminal_message = f"已停止于第 {it - 1} 轮，回滚并保留最优解 (RL={st.best_rl_db:.2f} dB)。"
                            break

                        # Stage-1 EqWall -> Stage-2 Discrete Vias transition for SIW
                        if eff_two_stage and not in_stage2:
                            if rl_cur >= target_rl_db - 1.0 or it > stage1_budget:
                                in_stage2 = True
                                cur_stage = "stage2_discrete"
                                st.stage = cur_stage
                                st.message = f"Stage-1 等效壁已收敛 (RL={rl_cur:.2f} dB)，切换 Stage-2 离散金属通孔终验..."
                                st.updated_at = time.time()
                                x_cur = x_best.copy()
                                oof_rescues_used = 0
                                (
                                    cur_payload,
                                    var_map,
                                    rl_cur,
                                    il_cur,
                                    res_cur,
                                    xc_cur,
                                    sp_cur,
                                    s2p_cur,
                                    dt_s,
                                    f3db_cur,
                                    rmse_cur,
                                    oof_cur,
                                    aux_cur,
                                ) = _evaluate_point(
                                    worker,
                                    x_cur,
                                    iter_idx=it,
                                    stage_label=cur_stage,
                                    eq_wall=False,
                                    max_delta_s=0.01,
                                    max_passes=16,
                                    is_first=False,
                                    delete_prev=True,
                                )
                                x_last_built = x_cur.copy()
                                eq_last_built = False
                                eval_count += 1
                                st.current_iter = it
                                x_best = x_cur.copy()
                                st.best_rl_db = rl_cur
                                st.best_il_db = il_cur
                                st.best_residual = res_cur
                                st.best_vars_mm = dict(var_map)
                                st.best_payload = copy.deepcopy(cur_payload)
                                st.best_s2p_path = s2p_cur
                                st.best_s_params = sp_cur
                                # Reset Jacobian & trust-region state for Stage-2 discrete-via physics
                                B = build_initial_jacobian(plan, x_c_star, fbw=fbw, filter_kind=kind)
                                diag_anchor = np.diag(B).copy()
                                planar_scales = np.maximum(0.01, 1.0 / np.maximum(np.abs(diag_anchor), 1e-3))
                                tr_state = TrustRegionState(trust_radius=1.0, lam=0.15)
                                prev_delta_s = 0.01
                                B, adj_s2 = _try_adjoint_jacobian_refresh(B, aux_cur, rmse_cur, oof_cur[0])
                                tol_s2 = _compute_tol_report(B, aux_cur)
                                if tol_s2 is not None:
                                    st.tolerance_margin_report = tol_s2
                                    best_worst_case_rl = float(tol_s2["worst_case_rl_db"])
                                st.history.append(
                                    PlanarAsmIterRecord(
                                        iteration=it,
                                        stage=cur_stage,
                                        variables_mm=var_map,
                                        inband_rl_db=rl_cur,
                                        inband_il_db=il_cur,
                                        cme_residual=res_cur,
                                        step_norm_mm=0.0,
                                        elapsed_s=dt_s,
                                        accepted=True,
                                        note="Stage-2 离散通孔墙精算校验",
                                        s2p_path=s2p_cur,
                                        worst_case_rl_db=float(tol_s2["worst_case_rl_db"]) if tol_s2 else None,
                                        adjoint_cols_updated=len(adj_s2),
                                    )
                                )
                                write_json_atomic(job_dir / "planar_asm_state.json", st.to_dict())
                                if rl_cur >= target_rl_db and not enable_design_centering:
                                    terminal_status = "converged"
                                    terminal_message = f"Stage-2 离散通孔终验一次达标 (RL={rl_cur:.2f} dB ≥ {target_rl_db:.1f} dB)。"
                                    break
                                continue

                        # Optional Item-6 Yield Design Centering step once nominal RL meets target
                        is_centering_step = False
                        centering_dx: np.ndarray | None = None
                        if (
                            (not eff_two_stage or in_stage2)
                            and (not is_lpf)
                            and rl_cur >= target_rl_db
                        ):
                            if (
                                enable_design_centering
                                and not centering_done
                                and rmse_cur <= 0.14
                                and aux_cur.get("eff_ext_cm") is not None
                                and aux_cur.get("disp_meta") is not None
                            ):
                                dmeta_c = aux_cur["disp_meta"]
                                dx_c_try, c_diag = compute_yield_centering_shift(
                                    x_cur=x_cur,
                                    lo=lo_vec,
                                    hi=hi_vec,
                                    max_steps=max_step_vec,
                                    cm_extracted=aux_cur["eff_ext_cm"],
                                    B=B,
                                    var_kinds=plan_kinds,
                                    var_indices=plan_indices,
                                    var_cm_pairs=plan_cm_pairs,
                                    freq_mhz=aux_cur["freq_mhz"],
                                    s11_fine_deemb=dmeta_c["deembedded_s11"],
                                    center_freq_mhz=center_freq_mhz,
                                    bandwidth_mhz=bandwidth_mhz,
                                    cnc_tolerance_mm=tol_mm,
                                    target_rl_db=target_rl_db,
                                    unloaded_q=dmeta_c["unloaded_q"],
                                    m_slope=dmeta_c["m_slope_matrix"],
                                    margin_lo=margin_lo,
                                    margin_hi=margin_hi,
                                )
                                centering_done = True
                                if c_diag.get("applied", 0.0) > 0.5:
                                    is_centering_step = True
                                    centering_dx = dx_c_try
                            if not is_centering_step:
                                terminal_status = "converged"
                                terminal_message = f"平面全波 Auto-ASM 已收敛 (RL={rl_cur:.2f} dB ≥ {target_rl_db:.1f} dB)。"
                                break

                        if not eff_two_stage and is_lpf and rl_cur >= target_rl_db and res_cur <= 0.12:
                            terminal_status = "converged"
                            terminal_message = f"平面全波 Auto-ASM 已收敛 (RL={rl_cur:.2f} dB ≥ {target_rl_db:.1f} dB)。"
                            break

                        # Compute next step
                        step_note_prefix = ""
                        is_oof_step = False
                        active_target_xc = x_c_star.copy()
                        if is_centering_step and centering_dx is not None:
                            dx = centering_dx
                            step_note_prefix = "工艺公差居中 (Design Centering)；"
                        elif is_lpf:
                            # Multi-DOF damped coordinate pattern search guided by cutoff & RL residual
                            dx = np.zeros(len(plan), dtype=np.float64)
                            if it == 1 and abs(f3db_cur - center_freq_mhz) / max(1.0, center_freq_mhz) > 0.04:
                                # First step aligns cutoff proportionally: f_c ∝ 1/L
                                scale_ratio = float(np.clip(f3db_cur / max(1.0, center_freq_mhz) - 1.0, -0.15, 0.15))
                                dx = np.clip(x_cur * scale_ratio, -max_step_vec, max_step_vec)
                            else:
                                c_i = lpf_coord_idx % len(plan)
                                dx[c_i] = lpf_coord_dir[c_i] * lpf_step_scale * max_step_vec[c_i]
                        elif oof_cur[0] and oof_rescues_used < 2:
                            # Out-Of-Frame center-frequency rescue before trusting off-band CME
                            is_oof_step = True
                            oof_rescues_used += 1
                            dx = compute_oof_rescue_step(x_cur, plan, oof_cur[1])
                            step_note_prefix = (
                                f"OOF 中心频移救援 (f_meas={oof_cur[2]:.1f} MHz → {center_freq_mhz:.1f} MHz, "
                                f"×{oof_cur[1]:.3f})；"
                            )
                        else:
                            # Item 3: End-stage Output Space Mapping (OSM) + passband |S11| minimax polishing
                            if (
                                rmse_cur <= 0.14
                                and res_cur <= 0.25
                                and rl_cur < target_rl_db
                                and aux_cur.get("eff_ext_cm") is not None
                                and aux_cur.get("disp_meta") is not None
                            ):
                                dmeta_o = aux_cur["disp_meta"]
                                m_osm, osm_diag = compute_osm_target_shift(
                                    cm_target,
                                    aux_cur["eff_ext_cm"],
                                    freq_mhz=aux_cur["freq_mhz"],
                                    s11_fine_deemb=dmeta_o["deembedded_s11"],
                                    center_freq_mhz=center_freq_mhz,
                                    bandwidth_mhz=bandwidth_mhz,
                                    unloaded_q=dmeta_o["unloaded_q"],
                                    m_slope=dmeta_o["m_slope_matrix"],
                                    target_rl_db=target_rl_db,
                                    enforce_symmetry=planar_sym,
                                )
                                if osm_diag.get("applied", 0.0) > 0.5:
                                    active_target_xc = extract_coarse_target_vector(m_osm, plan, ref_mat=mat)
                                    step_note_prefix += "OSM 极小极大精修；"

                            f_err = xc_cur - active_target_xc
                            # Item 6: Smooth margin-barrier trust-region LM step
                            if enable_margin_barrier:
                                dx = solve_margin_barrier_lm_step(
                                    B,
                                    f_err,
                                    x_cur,
                                    lo_vec,
                                    hi_vec,
                                    max_step_vec,
                                    margin_lo=margin_lo,
                                    margin_hi=margin_hi,
                                    lam=tr_state.lam,
                                    trust_radius=tr_state.trust_radius,
                                )
                            else:
                                dx = solve_trust_region_lm_step(
                                    B,
                                    f_err,
                                    max_step_vec,
                                    lam=tr_state.lam,
                                    trust_radius=tr_state.trust_radius,
                                )

                        x_cand = np.clip(x_cur + dx, lo_vec, hi_vec)
                        if snap_grid_mm > 0.0:
                            x_cand = np.array([_snap_mm(v, snap_grid_mm) for v in x_cand], dtype=np.float64)
                        actual_dx = x_cand - x_cur
                        step_norm = float(np.linalg.norm(actual_dx))
                        if step_norm < max(1e-4, 0.4 * snap_grid_mm):
                            terminal_status = (
                                "converged"
                                if (st.best_rl_db >= target_rl_db and (not is_lpf or st.best_residual <= 0.12))
                                else "completed"
                            )
                            terminal_message = f"步长已小于 PCB 网格精度 ({snap_grid_mm} mm)，结束迭代 (最优 RL={st.best_rl_db:.2f} dB)。"
                            break

                        st.current_iter = it
                        st.message = f"正在运行第 {it}/{max_iterations} 轮 ({cur_stage}, ||Δx||={step_norm:.3f} mm)..."
                        st.updated_at = time.time()

                        eq_flag = False if in_stage2 else stage1_eq
                        delta_s = 0.01 if (in_stage2 or it >= max_iterations - 1) else 0.02
                        passes = 16 if (in_stage2 or it >= max_iterations - 1) else 14

                        (
                            cand_payload,
                            cand_vars,
                            rl_cand,
                            il_cand,
                            res_cand,
                            xc_cand,
                            sp_cand,
                            s2p_cand,
                            dt_s,
                            f3db_cand,
                            rmse_cand,
                            oof_cand,
                            aux_cand,
                        ) = _evaluate_point(
                            worker,
                            x_cand,
                            iter_idx=it,
                            stage_label=cur_stage,
                            eq_wall=eq_flag,
                            max_delta_s=delta_s,
                            max_passes=passes,
                            is_first=False,
                            delete_prev=True,
                        )
                        x_last_built = x_cand.copy()
                        eq_last_built = eq_flag
                        eval_count += 1

                        jacobian_note = ""
                        adj_updated: set[int] = set()
                        tol_cand: dict[str, Any] | None = None
                        if is_lpf:
                            improved = res_cand < res_cur - 1e-3
                            c_i = lpf_coord_idx % len(plan)
                            if improved:
                                x_cur = x_cand
                                rl_cur, il_cur, res_cur, f3db_cur = rl_cand, il_cand, res_cand, f3db_cand
                                aux_cur = aux_cand
                                lpf_coord_flipped[c_i] = False
                                lpf_coord_idx += 1
                            else:
                                if not lpf_coord_flipped[c_i]:
                                    # Try opposite sign on the same coordinate before shrinking step size
                                    lpf_coord_dir[c_i] *= -1.0
                                    lpf_coord_flipped[c_i] = True
                                else:
                                    lpf_coord_flipped[c_i] = False
                                    lpf_step_scale = max(0.15, lpf_step_scale * 0.72)
                                    lpf_coord_idx += 1
                            is_better_best = res_cand < st.best_residual
                        else:
                            oof_improved = is_oof_step and (
                                abs(oof_cand[2] - center_freq_mhz) < abs(oof_cur[2] - center_freq_mhz) - 0.1 * bandwidth_mhz
                            )
                            improved = oof_improved or (rl_cand > rl_cur + 0.05) or (res_cand < res_cur * 0.96)
                            tr_updated_by_rho = False
                            mesh_changed = abs(delta_s - prev_delta_s) > 0.006
                            if not is_oof_step:
                                B_prev_step = B
                                B, adj_updated = _try_adjoint_jacobian_refresh(
                                    B, aux_cand, rmse_cand, oof_cand[0]
                                )
                                if (not mesh_changed) and should_update_broyden_jacobian(
                                    step_norm=step_norm,
                                    cme_fit_rmse_prev=rmse_cur,
                                    cme_fit_rmse_cand=rmse_cand,
                                ):
                                    df = xc_cand - xc_cur
                                    tr_state, _ = update_trust_region_state(
                                        tr_state,
                                        B_prev_step,
                                        actual_dx,
                                        xc_cur - active_target_xc,
                                        xc_cand - active_target_xc,
                                        lam_min=0.03,
                                        lam_max=4.0,
                                        radius_min=0.25,
                                        radius_max=1.35,
                                    )
                                    tr_updated_by_rho = True
                                    # Reset polluted Broyden Jacobian on sustained stagnation (matching coax ASM)
                                    if tr_state.stagnation_count >= 2 and len(adj_updated) < len(plan):
                                        B_phys = build_initial_jacobian(
                                            plan, x_c_star, fbw=fbw, filter_kind=kind
                                        )
                                        if not adj_updated:
                                            B = B_phys
                                        else:
                                            for c_i in range(len(plan)):
                                                if c_i not in adj_updated:
                                                    B[:, c_i] = B_phys[:, c_i]
                                        tr_state = TrustRegionState(
                                            trust_radius=max(0.45, tr_state.trust_radius),
                                            lam=min(0.4, max(0.08, tr_state.lam)),
                                            stagnation_count=0,
                                        )
                                        jacobian_note = "（连续停滞，已重置为物理初始雅可比）"
                                    # Keep exact adjoint columns frozen; Broyden-update remaining cols
                                    elif (improved or res_cand <= 1.25 * res_cur) and len(adj_updated) < len(plan):
                                        if adj_updated:
                                            broy_mask = planar_mask.copy()
                                            broy_mask[:, list(adj_updated)] = False
                                        else:
                                            broy_mask = planar_mask
                                        B = update_sparse_scaled_broyden(
                                            B,
                                            actual_dx,
                                            df,
                                            planar_scales,
                                            sparsity_mask=broy_mask,
                                            damping=0.65,
                                            diag_sign_anchor=diag_anchor,
                                        )
                                elif mesh_changed:
                                    jacobian_note = f"（网格加密 ΔS={prev_delta_s}→{delta_s}，已跳过割线更新防污染）"
                                elif step_norm > 1e-5:
                                    jacobian_note = f"（CME RMSE={max(rmse_cur, rmse_cand):.3f}>0.18，已跳过雅可比更新）"
                            prev_delta_s = delta_s

                            tol_cand = _compute_tol_report(B, aux_cand)
                            yield_promoted = (
                                is_centering_step
                                and rl_cand >= target_rl_db
                                and tol_cand is not None
                                and float(tol_cand["worst_case_rl_db"]) > best_worst_case_rl + 0.10
                            )
                            if yield_promoted:
                                st.used_design_centering = True
                                improved = True

                            if improved:
                                x_cur = x_cand
                                rl_cur, il_cur, res_cur, xc_cur = rl_cand, il_cand, res_cand, xc_cand
                                rmse_cur, oof_cur, aux_cur = rmse_cand, oof_cand, aux_cand
                                if not tr_updated_by_rho:
                                    tr_state = TrustRegionState(
                                        trust_radius=min(1.35, tr_state.trust_radius * 1.15),
                                        lam=max(0.03, tr_state.lam * 0.75),
                                        stagnation_count=0,
                                    )
                            elif not tr_updated_by_rho:
                                tr_state = TrustRegionState(
                                    trust_radius=max(0.25, tr_state.trust_radius * 0.55),
                                    lam=min(4.0, tr_state.lam * 2.5),
                                    stagnation_count=tr_state.stagnation_count + 1,
                                )
                            is_better_best = (
                                yield_promoted
                                or rl_cand > st.best_rl_db
                                or (abs(rl_cand - st.best_rl_db) < 0.05 and res_cand < st.best_residual)
                            )

                        if is_better_best:
                            x_best = x_cand.copy()
                            st.best_rl_db = rl_cand
                            st.best_il_db = il_cand
                            st.best_residual = res_cand
                            st.best_vars_mm = dict(cand_vars)
                            st.best_payload = copy.deepcopy(cand_payload)
                            st.best_s2p_path = s2p_cand
                            st.best_s_params = sp_cand
                            if tol_cand is not None:
                                st.tolerance_margin_report = tol_cand
                                best_worst_case_rl = max(
                                    best_worst_case_rl, float(tol_cand["worst_case_rl_db"])
                                )

                        st.history.append(
                            PlanarAsmIterRecord(
                                iteration=it,
                                stage=cur_stage,
                                variables_mm=cand_vars,
                                inband_rl_db=rl_cand,
                                inband_il_db=il_cand,
                                cme_residual=res_cand,
                                step_norm_mm=step_norm,
                                elapsed_s=dt_s,
                                accepted=improved,
                                note=(
                                    step_note_prefix
                                    + ("已接受新步长" if improved else "未优于当前点，已调整阻尼/搜索方向")
                                    + jacobian_note
                                ),
                                s2p_path=s2p_cand,
                                worst_case_rl_db=float(tol_cand["worst_case_rl_db"]) if tol_cand else None,
                                adjoint_cols_updated=len(adj_updated),
                            )
                        )
                        write_json_atomic(job_dir / "planar_asm_state.json", st.to_dict())

                        if (not eff_two_stage or in_stage2) and (
                            (not is_lpf and st.best_rl_db >= target_rl_db and (not enable_design_centering or centering_done))
                            or (is_lpf and st.best_rl_db >= target_rl_db and st.best_residual <= 0.12)
                        ):
                            terminal_status = "converged"
                            terminal_message = f"全波闭环已达标收敛 (RL={st.best_rl_db:.2f} dB ≥ {target_rl_db:.1f} dB)。"
                            break

                    # Ensure SIW finishes on discrete via fence when budget ran out in Stage-1
                    if eff_two_stage and not in_stage2 and terminal_status != "stopped":
                        st.stage = "stage2_discrete"
                        (
                            cand_payload,
                            cand_vars,
                            rl_cand,
                            il_cand,
                            res_cand,
                            _,
                            sp_cand,
                            s2p_cand,
                            dt_s,
                            _,
                            _,
                            _,
                            aux_fin,
                        ) = _evaluate_point(
                            worker,
                            x_best,
                            iter_idx=max_iterations + 1,
                            stage_label="stage2_discrete",
                            eq_wall=False,
                            max_delta_s=0.01,
                            max_passes=16,
                            is_first=False,
                            delete_prev=True,
                        )
                        tol_fin = _compute_tol_report(B, aux_fin)
                        if tol_fin is not None:
                            st.tolerance_margin_report = tol_fin
                        x_last_built = x_best.copy()
                        eq_last_built = False
                        eval_count += 1
                        st.best_rl_db = rl_cand
                        st.best_il_db = il_cand
                        st.best_residual = res_cand
                        st.best_vars_mm = dict(cand_vars)
                        st.best_payload = copy.deepcopy(cand_payload)
                        st.best_s2p_path = s2p_cand
                        st.best_s_params = sp_cand
                        st.history.append(
                            PlanarAsmIterRecord(
                                iteration=max_iterations + 1,
                                stage="stage2_discrete",
                                variables_mm=cand_vars,
                                inband_rl_db=rl_cand,
                                inband_il_db=il_cand,
                                cme_residual=res_cand,
                                step_norm_mm=0.0,
                                elapsed_s=dt_s,
                                accepted=True,
                                note="最终 Stage-2 离散通孔校验",
                                s2p_path=s2p_cand,
                            )
                        )
                        terminal_status = "converged" if st.best_rl_db >= target_rl_db else "completed"

                    # Roll back .aedt project cleanly to x_best whenever last built candidate != x_best
                    st.stage = "finalizing"
                    if not np.allclose(x_last_built, x_best, atol=1e-5):
                        rb_payload, rb_vars = apply_planar_asm_vector(
                            base_payload,
                            plan,
                            x_best,
                            snap_grid_mm=snap_grid_mm,
                            equivalent_wall_mode=eq_last_built,
                        )
                        rb_suffix = "ASM_EqWall" if eq_last_built else "ASM_Full"
                        rb_script, rb_dname = _write_build_script(
                            rb_payload,
                            rb_vars,
                            design_suffix=rb_suffix,
                            max_delta_s=0.01,
                            max_passes=16,
                            script_name="build_rollback_best.py",
                        )
                        worker.rebuild_stage(
                            build_script_path=str(rb_script),
                            half_symmetry=False,
                            even_name="",
                            odd_name="",
                            full_name=rb_dname,
                            delete_previous_designs=True,
                        )

                    if not terminal_message:
                        terminal_status = (
                            "converged"
                            if (st.best_rl_db >= target_rl_db and (not is_lpf or st.best_residual <= 0.12))
                            else "completed"
                        )
                        terminal_message = (
                            f"自动闭环完成（共 {eval_count} 次仿真，最优 RL={st.best_rl_db:.2f} dB，IL={st.best_il_db:.2f} dB）。"
                        )

                    if st.best_s2p_path and Path(st.best_s2p_path).is_file():
                        (job_dir / "final_hfss.s2p").write_text(
                            Path(st.best_s2p_path).read_text(encoding="utf-8", errors="ignore"),
                            encoding="utf-8",
                        )

                    try:
                        worker.prune_non_nominal()
                    except Exception:
                        pass

                    if auto_writeback_project_id and terminal_status in ("converged", "completed", "stopped"):
                        try:
                            from app.services.workspace_sync import writeback_hfss_job_to_project

                            snap_dict = st.to_dict()
                            snap_dict["status"] = terminal_status
                            st.writeback_result = writeback_hfss_job_to_project(
                                project_id=auto_writeback_project_id,
                                job_state=snap_dict,
                                center_freq_mhz=center_freq_mhz,
                                bandwidth_mhz=bandwidth_mhz,
                                target_matrix=mat.tolist(),
                                topology=topology,
                            )
                        except Exception as wb_exc:
                            st.writeback_result = {"ok": False, "error": str(wb_exc)}

                    final_status = terminal_status
                    final_message = terminal_message

                except Exception as exc:
                    final_status = "failed"
                    final_message = f"平面/SIW Auto-ASM 失败: {exc}"
                finally:
                    if worker is not None:
                        try:
                            worker.close()
                        except Exception:
                            pass
                    try:
                        with self._lock:
                            if self._active_worker is worker:
                                self._active_worker = None
                            if self._active_job_id == job_id:
                                self._active_job_id = None
                            if self._active_thread is threading.current_thread():
                                self._active_thread = None
                            st.status = final_status
                            st.message = final_message
                            st.updated_at = time.time()
                        release_com_slot(job_id)
                        write_json_atomic(job_dir / "planar_asm_state.json", st.to_dict())
                    finally:
                        release_job_lease(job_dir)

            t = threading.Thread(target=_run_loop, name=f"planar-asm-{job_id}", daemon=True)
            with self._lock:
                if self._shutting_down:
                    raise ValueError("后端正在关闭，无法启动新的平面/SIW Auto-ASM 任务。")
                self._jobs[job_id] = st
                prune_terminal_dict(
                    self._jobs,
                    max_terminal=50,
                    ttl_s=86400.0,
                    is_terminal=lambda s: s.status in ("converged", "completed", "stopped", "failed"),
                    get_timestamp=lambda s: s.updated_at,
                )
                self._active_thread = t
                t.start()
                started_thread = True
            return st.to_dict()
        finally:
            if not started_thread:
                if lease_acquired and job_dir is not None:
                    try:
                        release_job_lease(job_dir)
                    except Exception:
                        pass
                with self._lock:
                    self._jobs.pop(job_id, None)
                    if self._active_job_id == job_id:
                        self._active_job_id = None
                release_com_slot(job_id)

    def build_report(self, job_id: str) -> dict[str, Any]:
        """Generate standalone offline Markdown + HTML verification report for a Planar/SIW Auto-ASM job."""
        st_dict = self.get_job(job_id)
        rows_md = [
            "| Iter | Stage | RL (dB) | IL (dB) | CME Residual | Step (mm) | Time (s) | Note |",
            "|---:|:---|---:|---:|---:|---:|---:|:---|",
        ]
        rows_html = []
        for h in st_dict.get("history") or []:
            rows_md.append(
                f"| {h['iteration']} | {h['stage']} | {h['inband_rl_db']:.2f} | {h['inband_il_db']:.2f} | "
                f"{h['cme_residual']:.4f} | {h['step_norm_mm']:.3f} | {h['elapsed_s']:.1f} | {h['note']} |"
            )
            rows_html.append(
                "<tr>"
                f"<td>{h['iteration']}</td><td>{html.escape(str(h['stage']))}</td>"
                f"<td>{h['inband_rl_db']:.2f}</td><td>{h['inband_il_db']:.2f}</td>"
                f"<td>{h['cme_residual']:.4f}</td><td>{h['step_norm_mm']:.3f}</td>"
                f"<td>{h['elapsed_s']:.1f}</td><td>{html.escape(str(h['note']))}</td>"
                "</tr>"
            )
        var_lines = [f"- `{k}` = **{v:.4f} mm**" for k, v in (st_dict.get("best_vars_mm") or {}).items()]
        md = "\n".join(
            [
                f"# Planar / SIW HFSS Auto-ASM Report ({st_dict['job_id']})",
                "",
                f"- **Filter Kind**: `{st_dict['filter_kind']}` (Order N={st_dict['order']})",
                f"- **Status**: `{st_dict['status']}` — {st_dict['message']}",
                f"- **Best In-Band RL**: `{st_dict['best_rl_db']} dB` (Target `{st_dict['target_rl_db']} dB`)",
                f"- **Best In-Band IL**: `{st_dict['best_il_db']} dB`",
                f"- **Manufacturing Snap Grid**: `{st_dict['snap_grid_mm']} mm`",
                "",
                "## Converged Dimensions (mm)",
                *var_lines,
                "",
                "## Iteration History",
                *rows_md,
            ]
        )
        html_doc = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"/>
<title>Planar/SIW Auto-ASM Report {html.escape(st_dict['job_id'])}</title>
<style>body{{font-family:Segoe UI,Microsoft YaHei,sans-serif;max-width:920px;margin:24px auto;padding:0 16px;color:#0f172a}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{border:1px solid #cbd5e1;padding:6px 8px;text-align:left}}
th{{background:#f1f5f9}}code{{background:#f1f5f9;padding:1px 4px;border-radius:3px}}</style></head>
<body><h1>Planar / SIW HFSS Auto-ASM Verification Report</h1>
<p><strong>Job:</strong> <code>{html.escape(st_dict['job_id'])}</code> · <strong>Kind:</strong> <code>{html.escape(st_dict['filter_kind'])}</code> · <strong>Best RL:</strong> {st_dict['best_rl_db']} dB · <strong>Best IL:</strong> {st_dict['best_il_db']} dB</p>
<table><thead><tr><th>Iter</th><th>Stage</th><th>RL (dB)</th><th>IL (dB)</th><th>Residual</th><th>Step (mm)</th><th>Time (s)</th><th>Note</th></tr></thead>
<tbody>{''.join(rows_html)}</tbody></table></body></html>"""
        return {"job_id": job_id, "markdown": md, "html": html_doc}


planar_asm_manager = PlanarAutoAsmManager()
