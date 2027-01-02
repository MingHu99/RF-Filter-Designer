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
from app.services.planar_asm_math import (
    COARSE_DELTA_S_MIN,
    FINE_VERIFY_MAX_DELTA_S,
    FINE_VERIFY_MAX_PASSES,
    LPF_CONVERGED_RESIDUAL_MAX,
    LPF_PROMOTE_RESIDUAL_MAX,
    PlanarFidelityProfile,
    _fidelity_changed,
    _is_coarse_evaluation,
    _is_lpf_candidate_better,
    _is_lpf_converged,
    _select_planar_fidelity_profile,
    build_initial_jacobian,
    build_planar_interaction_mask,
    compute_oof_rescue_step,
    detect_oof_frequency_shift_scale,
    evaluate_bpf_metrics,
    evaluate_lpf_composite_residual,
    evaluate_passband_metrics,
    extract_coarse_target_vector,
    should_update_broyden_jacobian,
)
from app.services.planar_asm_plan import (
    PLANAR_SIW_KINDS,
    PlanarAsmIterRecord,
    PlanarAsmJobState,
    PlanarAsmVarSpec,
    _relayout_siw_cavities,
    _resync_siw_cross_slots,
    _snap_mm,
    apply_planar_asm_vector,
    build_planar_asm_var_plan,
    is_matrix_symmetric,
)
from app.services.planar_asm_report import build_planar_asm_report


__all__ = [
    "copy",
    "html",
    "json",
    "math",
    "threading",
    "time",
    "uuid",
    "dataclass",
    "field",
    "Path",
    "Any",
    "Callable",
    "np",
    "ensure_bundle_root_on_sys_path",
    "get_aedt_worker_script",
    "_PROJECT_ROOT",
    "TrustRegionState",
    "compute_adjoint_coarse_jacobian",
    "compute_default_safety_margins",
    "compute_osm_target_shift",
    "compute_yield_centering_shift",
    "evaluate_tolerance_margin_report",
    "extract_asm_coupling_matrix_adaptive",
    "solve_margin_barrier_lm_step",
    "solve_trust_region_lm_step",
    "update_sparse_scaled_broyden",
    "update_trust_region_state",
    "CouplingMatrix",
    "release_com_slot",
    "resolve_aedt_python",
    "try_acquire_com_slot",
    "prune_terminal_dict",
    "AedtWorkerProtocol",
    "PersistentAedtWorker",
    "_load_and_group_adjoint_derivatives",
    "parse_touchstone_s2p_string",
    "acquire_job_lease",
    "get_hfss_jobs_root",
    "prune_hfss_jobs",
    "release_job_lease",
    "touch_job_lease",
    "write_json_atomic",
    "build_native_planar_or_siw_hfss_script",
    "build_model_from_payload",
    "PLANAR_SIW_KINDS",
    "PlanarAsmVarSpec",
    "PlanarAsmIterRecord",
    "PlanarAsmJobState",
    "_snap_mm",
    "is_matrix_symmetric",
    "build_planar_asm_var_plan",
    "_relayout_siw_cavities",
    "_resync_siw_cross_slots",
    "apply_planar_asm_vector",
    "extract_coarse_target_vector",
    "build_planar_interaction_mask",
    "build_initial_jacobian",
    "evaluate_passband_metrics",
    "evaluate_lpf_composite_residual",
    "LPF_CONVERGED_RESIDUAL_MAX",
    "LPF_PROMOTE_RESIDUAL_MAX",
    "COARSE_DELTA_S_MIN",
    "FINE_VERIFY_MAX_DELTA_S",
    "FINE_VERIFY_MAX_PASSES",
    "_is_lpf_converged",
    "_is_lpf_candidate_better",
    "PlanarFidelityProfile",
    "_is_coarse_evaluation",
    "_fidelity_changed",
    "_select_planar_fidelity_profile",
    "detect_oof_frequency_shift_scale",
    "compute_oof_rescue_step",
    "should_update_broyden_jacobian",
    "PlanarAutoAsmManager",
    "planar_asm_manager",
    "build_planar_asm_report",
]


def build_native_planar_or_siw_hfss_script(*args: Any, **kwargs: Any) -> str:
    from bridge_em.hfss_planar_siw import build_native_planar_or_siw_hfss_script as _fn

    return _fn(*args, **kwargs)


def build_model_from_payload(*args: Any, **kwargs: Any) -> Any:
    from bridge_em.model_factory import build_model_from_payload as _fn

    return _fn(*args, **kwargs)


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

        def _open_loop_geometry(x: np.ndarray) -> list[dict[str, Any]]:
            from bridge_em.hfss_planar_siw import _extract_planar_spec

            design, _ = apply_planar_asm_vector(payload, plan, x, snap_grid_mm=snap_grid_mm)
            spec = _extract_planar_spec(
                build_model_from_payload(design),
                center_freq_mhz=center_freq_mhz, bandwidth_mhz=bandwidth_mhz,
            )
            return spec["copper_polys"]

        def _open_loop_activity(x: np.ndarray) -> tuple[list[dict[str, Any]], np.ndarray]:
            # Probe the manufactured coordinates exported to HFSS. An outward
            # move at a mechanical stop is allowed to have zero sensitivity.
            geometry = _open_loop_geometry(x)
            active = np.zeros(len(plan), dtype=bool)
            step = snap_grid_mm if snap_grid_mm > 0 else 0.01
            for i, var in enumerate(plan):
                for direction in (-1, 1):
                    probe = x.copy()
                    probe[i] = np.clip(x[i] + direction * step, var.lo, var.hi)
                    if probe[i] != x[i] and _open_loop_geometry(probe) != geometry:
                        active[i] = True
            return geometry, active

        is_open_loop = kind == "microstrip_open_loop"
        if is_open_loop:
            initial = np.array([var.init_val for var in plan], dtype=float)
            _, active = _open_loop_activity(initial)
            inactive = [var.name for var, moves in zip(plan, active) if not moves]
            if inactive:
                raise ValueError(f"制造步进未改变开环 HFSS 铜箔几何，失效变量 {', '.join(inactive)}")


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
                sweep_type: str = "Interpolating",
            ) -> tuple[Path, str]:
                dname = f"RF_Filter_{kind}_N{n}_{design_suffix}"
                eff_sweep_type = "Interpolating" if is_lpf else str(sweep_type or "Interpolating")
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
                        sweep_type=eff_sweep_type,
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
                        sweep_type=eff_sweep_type,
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
                iter_idx: int | str,
                stage_label: str,
                eq_wall: bool | None,
                max_delta_s: float,
                max_passes: int,
                is_first: bool,
                delete_prev: bool = True,
                sweep_type: str = "Interpolating",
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
                # Unique per-iteration design name: rebuild_stage activates the new design BEFORE
                # deleting the previous iteration's design (avoids AEDT 2026.1 active-design
                # DeleteDesign RPC_E_SERVERFAULT when Iter-1 replaces the solved Pass-0 design).
                suffix = f"ASM_EqWall_i{iter_idx}" if eq_wall else f"ASM_Full_i{iter_idx}"
                script_path, dname = _write_build_script(
                    cur_payload,
                    var_map,
                    design_suffix=suffix,
                    max_delta_s=max_delta_s,
                    max_passes=max_passes,
                    script_name=f"build_iter_{iter_idx}_{stage_label}.py",
                    sweep_type=sweep_type,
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
                bpf = None
                if is_lpf:
                    rl_db, il_db = evaluate_passband_metrics(
                        freq_mhz, s11, s21, center_freq_mhz=center_freq_mhz,
                        bandwidth_mhz=bandwidth_mhz, is_lowpass=True,
                    )
                    oof_info = (False, 1.0, float(center_freq_mhz))
                else:
                    oof_info = detect_oof_frequency_shift_scale(
                        freq_mhz, s21, center_freq_mhz=center_freq_mhz,
                        bandwidth_mhz=bandwidth_mhz, s11=s11,
                    )
                    bpf = evaluate_bpf_metrics(
                        freq_mhz, s11, s21, s22, center_freq_mhz=center_freq_mhz,
                        bandwidth_mhz=bandwidth_mhz, detuned=oof_info[0],
                    )
                    if not bpf.covered:
                        raise ValueError("S2P 未完整覆盖目标通带或包含无效采样，无法判定收敛。")
                    rl_db, il_db = bpf.rl_db, bpf.il_db
                s_params_dict = {
                    "freq_mhz": [round(float(f), 3) for f in freq_mhz],
                    "s11_db": [round(float(20.0 * math.log10(max(abs(v), 1e-12))), 3) for v in s11],
                    "s21_db": [round(float(20.0 * math.log10(max(abs(v), 1e-12))), 3) for v in s21],
                    "s22_db": [round(float(20.0 * math.log10(max(abs(v), 1e-12))), 3) for v in s22],
                }
                f_3db = float(center_freq_mhz)
                cme_fit_rmse = 0.0
                eval_aux: dict[str, Any] = {
                    "bpf_ok": bpf is not None and bpf.meets_target(target_rl_db),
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
                        order=n,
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

                    def _build_calibrated_initial_jacobian() -> np.ndarray:
                        b0 = build_initial_jacobian(plan, x_c_star, fbw=fbw, filter_kind=kind)
                        for idx_v, spec_v in enumerate(plan):
                            if spec_v.kind == "tap_offset" and spec_v.hi > 0.5 and spec_v.init_val < 0.20 * spec_v.hi:
                                # Guard legacy near-zero tap_offset payloads from 1/0.15 Jacobian inflation
                                eff_x0 = max(0.15, float(spec_v.init_val), 0.22 * float(spec_v.hi))
                                t_v = abs(float(x_c_star[idx_v]))
                                sens_v = 1.2 * max(0.30, t_v) / eff_x0
                                b0[idx_v, idx_v] = spec_v.expected_sign * max(0.15, min(15.0, sens_v))
                        return b0

                    x_cur = np.array([v.init_val for v in plan], dtype=np.float64)
                    x_best = x_cur.copy()
                    x_last_built = x_cur.copy()
                    eq_last_built: bool | None = True if eff_two_stage else None
                    B = _build_calibrated_initial_jacobian()
                    diag_anchor = np.diag(B).copy()
                    planar_scales = np.maximum(0.01, 1.0 / np.maximum(np.abs(diag_anchor), 1e-3))
                    planar_mask = build_planar_interaction_mask(plan, n)
                    tr_state = TrustRegionState(trust_radius=1.0, lam=0.15)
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
                    pass0_profile = _select_planar_fidelity_profile(
                        is_lpf=is_lpf,
                        rl_db=None,
                        target_rl_db=target_rl_db,
                        iteration=0,
                        max_iterations=max_iterations,
                        in_stage2=False,
                        filter_kind=kind,
                    )
                    prev_delta_s: float = float(pass0_profile.max_delta_s)
                    prev_sweep_type: str = str(pass0_profile.sweep_type)
                    cur_eval_delta_s: float = float(pass0_profile.max_delta_s)
                    cur_eval_sweep_type: str = str(pass0_profile.sweep_type)
                    best_eval_delta_s: float = cur_eval_delta_s
                    best_eval_sweep_type: str = cur_eval_sweep_type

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

                    def _needs_verification(delta: float, sweep: str) -> bool:
                        if is_lpf:
                            return _is_coarse_evaluation(delta, sweep)
                        return sweep != "Interpolating" or delta > FINE_VERIFY_MAX_DELTA_S + 1e-12

                    def _best_is_converged() -> bool:
                        if is_lpf:
                            return _is_lpf_converged(st.best_rl_db, st.best_residual, target_rl_db)
                        if eff_two_stage and not in_stage2:
                            return False
                        return best_bpf_ok and (not enable_design_centering or centering_done)

                    def _fine_verify_point(
                        x_point: np.ndarray,
                        *,
                        iter_tag: int | str,
                        eq_wall: bool | None,
                    ) -> tuple[Any, ...]:
                        nonlocal eval_count, x_last_built, eq_last_built
                        verified = _evaluate_point(
                            worker,
                            x_point,
                            iter_idx=iter_tag,
                            stage_label=cur_stage,
                            eq_wall=eq_wall,
                            max_delta_s=FINE_VERIFY_MAX_DELTA_S,
                            max_passes=FINE_VERIFY_MAX_PASSES,
                            sweep_type="Interpolating",
                            is_first=False,
                            delete_prev=True,
                        )
                        eval_count += 1
                        x_last_built = x_point.copy()
                        eq_last_built = eq_wall
                        return verified

                    def _verify_best_fine(iter_tag: int | str, *, history_iteration: int) -> None:
                        nonlocal cur_payload, var_map, rl_cur, il_cur, res_cur, xc_cur, sp_cur, s2p_cur
                        nonlocal f3db_cur, rmse_cur, oof_cur, aux_cur, cur_eval_delta_s, cur_eval_sweep_type
                        nonlocal best_eval_delta_s, best_eval_sweep_type, best_worst_case_rl, best_bpf_ok
                        nonlocal prev_delta_s, prev_sweep_type
                        eq_wall_fine = False if in_stage2 else stage1_eq
                        verified = _fine_verify_point(x_best, iter_tag=iter_tag, eq_wall=eq_wall_fine)
                        (
                            v_payload,
                            v_vars,
                            v_rl,
                            v_il,
                            v_res,
                            v_xc,
                            v_sp,
                            v_s2p,
                            v_dt,
                            v_f3db,
                            v_rmse,
                            v_oof,
                            v_aux,
                        ) = verified
                        st.best_rl_db = v_rl
                        st.best_il_db = v_il
                        st.best_residual = v_res
                        st.best_vars_mm = dict(v_vars)
                        st.best_payload = copy.deepcopy(v_payload)
                        st.best_s2p_path = v_s2p
                        st.best_s_params = v_sp
                        best_bpf_ok = v_aux["bpf_ok"]
                        best_eval_delta_s = FINE_VERIFY_MAX_DELTA_S
                        best_eval_sweep_type = "Interpolating"
                        if np.allclose(x_cur, x_best, atol=1e-9):
                            cur_payload = v_payload
                            var_map = v_vars
                            rl_cur, il_cur, res_cur, xc_cur = v_rl, v_il, v_res, v_xc
                            sp_cur, s2p_cur = v_sp, v_s2p
                            f3db_cur, rmse_cur, oof_cur, aux_cur = v_f3db, v_rmse, v_oof, v_aux
                            cur_eval_delta_s = FINE_VERIFY_MAX_DELTA_S
                            cur_eval_sweep_type = "Interpolating"
                            prev_delta_s = FINE_VERIFY_MAX_DELTA_S
                            prev_sweep_type = "Interpolating"
                        tol_v = _compute_tol_report(B, v_aux)
                        if tol_v is not None:
                            st.tolerance_margin_report = tol_v
                            best_worst_case_rl = max(best_worst_case_rl, float(tol_v["worst_case_rl_db"]))
                        st.history.append(
                            PlanarAsmIterRecord(
                                iteration=history_iteration,
                                stage=cur_stage,
                                variables_mm=dict(v_vars),
                                inband_rl_db=v_rl,
                                inband_il_db=v_il,
                                cme_residual=v_res,
                                step_norm_mm=0.0,
                                elapsed_s=v_dt,
                                accepted=True,
                                note="粗网格粗评达标→细网格复核最优解",
                                s2p_path=v_s2p,
                                worst_case_rl_db=float(tol_v["worst_case_rl_db"]) if tol_v else None,
                            )
                        )

                    # Pass-0 evaluation
                    st.message = (
                        f"正在求解 Pass-0 初始模型 ({cur_stage}, "
                        f"{pass0_profile.sweep_type}/ΔS={pass0_profile.max_delta_s:.3f})..."
                    )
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
                        max_delta_s=pass0_profile.max_delta_s,
                        max_passes=pass0_profile.max_passes,
                        is_first=True,
                        sweep_type=pass0_profile.sweep_type,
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
                    best_bpf_ok = aux_cur["bpf_ok"]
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
                                    sweep_type="Interpolating",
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
                                best_bpf_ok = aux_cur["bpf_ok"]
                                # Reset Jacobian & trust-region state for Stage-2 discrete-via physics
                                B = _build_calibrated_initial_jacobian()
                                diag_anchor = np.diag(B).copy()
                                planar_scales = np.maximum(0.01, 1.0 / np.maximum(np.abs(diag_anchor), 1e-3))
                                tr_state = TrustRegionState(trust_radius=1.0, lam=0.15)
                                prev_delta_s = 0.01
                                prev_sweep_type = "Interpolating"
                                cur_eval_delta_s = 0.01
                                cur_eval_sweep_type = "Interpolating"
                                best_eval_delta_s = 0.01
                                best_eval_sweep_type = "Interpolating"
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
                                if best_bpf_ok and not enable_design_centering:
                                    terminal_status = "converged"
                                    terminal_message = f"Stage-2 离散通孔终验一次达标 (RL={rl_cur:.2f} dB ≥ {target_rl_db:.1f} dB)。"
                                    break
                                continue

                        # Critical guard: never declare converged from a coarse/Fast evaluation.
                        # (e.g. Pass-0 Fast/0.04 unexpectedly hits target RL directly)
                        if (
                            (not eff_two_stage or in_stage2)
                            and _needs_verification(cur_eval_delta_s, cur_eval_sweep_type)
                            and (rl_cur >= target_rl_db if is_lpf else aux_cur["bpf_ok"])
                        ):
                            (
                                cur_payload,
                                var_map,
                                rl_cur,
                                il_cur,
                                res_cur,
                                xc_cur,
                                sp_cur,
                                s2p_cur,
                                verify_dt,
                                f3db_cur,
                                rmse_cur,
                                oof_cur,
                                aux_cur,
                            ) = _fine_verify_point(
                                x_cur,
                                iter_tag=f"{it}h",
                                eq_wall=False if in_stage2 else stage1_eq,
                            )
                            dt_s += verify_dt
                            cur_eval_delta_s = FINE_VERIFY_MAX_DELTA_S
                            cur_eval_sweep_type = "Interpolating"
                            prev_delta_s = FINE_VERIFY_MAX_DELTA_S
                            prev_sweep_type = "Interpolating"
                            tol_v = _compute_tol_report(B, aux_cur)
                            if tol_v is not None:
                                st.tolerance_margin_report = tol_v
                                best_worst_case_rl = max(
                                    best_worst_case_rl, float(tol_v["worst_case_rl_db"])
                                )
                            promote_verified = (
                                np.allclose(x_cur, x_best, atol=1e-9)
                                or _needs_verification(best_eval_delta_s, best_eval_sweep_type)
                                or (
                                    is_lpf
                                    and _is_lpf_candidate_better(
                                        rl_cur, res_cur, st.best_rl_db, st.best_residual, target_rl_db
                                    )
                                )
                                or ((not is_lpf) and (aux_cur["bpf_ok"], rl_cur) > (best_bpf_ok, st.best_rl_db))
                            )
                            if promote_verified:
                                x_best = x_cur.copy()
                                st.best_rl_db = rl_cur
                                st.best_il_db = il_cur
                                st.best_residual = res_cur
                                st.best_vars_mm = dict(var_map)
                                st.best_payload = copy.deepcopy(cur_payload)
                                st.best_s2p_path = s2p_cur
                                st.best_s_params = sp_cur
                                best_bpf_ok = aux_cur["bpf_ok"]
                                best_eval_delta_s = FINE_VERIFY_MAX_DELTA_S
                                best_eval_sweep_type = "Interpolating"
                            st.history.append(
                                PlanarAsmIterRecord(
                                    iteration=it - 1,
                                    stage=cur_stage,
                                    variables_mm=dict(var_map),
                                    inband_rl_db=rl_cur,
                                    inband_il_db=il_cur,
                                    cme_residual=res_cur,
                                    step_norm_mm=0.0,
                                    elapsed_s=verify_dt,
                                    accepted=True,
                                    note="粗网格达标→细网格复核",
                                    s2p_path=s2p_cur,
                                    worst_case_rl_db=float(tol_v["worst_case_rl_db"]) if tol_v else None,
                                )
                            )
                            write_json_atomic(job_dir / "planar_asm_state.json", st.to_dict())

                        # Optional Item-6 Yield Design Centering step once nominal RL meets target
                        is_centering_step = False
                        centering_dx: np.ndarray | None = None
                        if (
                            (not eff_two_stage or in_stage2)
                            and (not is_lpf)
                            and aux_cur["bpf_ok"]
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

                        if not eff_two_stage and is_lpf and _is_lpf_converged(
                            rl_cur, res_cur, target_rl_db
                        ):
                            terminal_status = "converged"
                            terminal_message = f"平面全波 Auto-ASM 已收敛 (RL={rl_cur:.2f} dB ≥ {target_rl_db:.1f} dB)。"
                            break

                        # Select fidelity profile for iteration `it` upfront so OSM never fires on
                        # a coarse/Fast baseline or simultaneously with a mesh/sweep fidelity upgrade.
                        eq_flag = False if in_stage2 else stage1_eq
                        step_profile = _select_planar_fidelity_profile(
                            is_lpf=is_lpf,
                            rl_db=rl_cur,
                            target_rl_db=target_rl_db,
                            iteration=it,
                            max_iterations=max_iterations,
                            in_stage2=in_stage2,
                            filter_kind=kind,
                        )
                        delta_s = float(step_profile.max_delta_s)
                        passes = int(step_profile.max_passes)
                        sweep_type = str(step_profile.sweep_type)
                        will_upgrade_fidelity = (
                            (delta_s < cur_eval_delta_s - 0.004)
                            or (cur_eval_sweep_type == "Fast" and sweep_type == "Interpolating")
                        )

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
                            # Item 3: End-stage Output Space Mapping (OSM) + passband |S11| minimax polishing.
                            # Strictly restricted to already-verified high-fidelity Interpolating baselines
                            # with a formed passband and tight residual (never on Fast or during fidelity switch).
                            if (
                                not _needs_verification(cur_eval_delta_s, cur_eval_sweep_type)
                                and not will_upgrade_fidelity
                                and rmse_cur <= 0.14
                                and res_cur <= 0.18
                                and rl_cur >= max(8.0, 0.5 * target_rl_db)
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
                        if is_open_loop:
                            geometry, active = _open_loop_activity(x_cur)
                            x_cand[~active] = x_cur[~active]
                            if _open_loop_geometry(x_cand) == geometry:
                                x_cand = x_cur.copy()
                        actual_dx = x_cand - x_cur
                        step_norm = float(np.linalg.norm(actual_dx))
                        if step_norm < max(1e-4, 0.4 * snap_grid_mm):
                            if _needs_verification(
                                best_eval_delta_s, best_eval_sweep_type
                            ) and (st.best_rl_db >= target_rl_db if is_lpf else best_bpf_ok):
                                _verify_best_fine(f"{it}b", history_iteration=it)
                            terminal_status = "converged" if _best_is_converged() else "completed"
                            terminal_message = f"步长已小于 PCB 网格精度 ({snap_grid_mm} mm)，结束迭代 (最优 RL={st.best_rl_db:.2f} dB)。"
                            break

                        st.current_iter = it
                        st.message = (
                            f"正在运行第 {it}/{max_iterations} 轮 ({cur_stage}, ||Δx||={step_norm:.3f} mm, "
                            f"{sweep_type}/ΔS={delta_s:.3f}/{passes} passes)..."
                        )
                        st.updated_at = time.time()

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
                            sweep_type=sweep_type,
                        )
                        x_last_built = x_cand.copy()
                        eq_last_built = eq_flag
                        eval_count += 1
                        cand_eval_delta_s = delta_s
                        cand_eval_sweep_type = sweep_type
                        verified_fine_note = ""
                        if (
                            _needs_verification(cand_eval_delta_s, cand_eval_sweep_type)
                            and (rl_cand >= target_rl_db if is_lpf else aux_cand["bpf_ok"])
                        ):
                            (
                                cand_payload,
                                cand_vars,
                                rl_cand,
                                il_cand,
                                res_cand,
                                xc_cand,
                                sp_cand,
                                s2p_cand,
                                verify_dt,
                                f3db_cand,
                                rmse_cand,
                                oof_cand,
                                aux_cand,
                            ) = _fine_verify_point(x_cand, iter_tag=f"{it}v", eq_wall=eq_flag)
                            dt_s += verify_dt
                            cand_eval_delta_s = FINE_VERIFY_MAX_DELTA_S
                            cand_eval_sweep_type = "Interpolating"
                            verified_fine_note = "（粗网格命中目标→已细网格复核）；"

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
                                cur_eval_delta_s = cand_eval_delta_s
                                cur_eval_sweep_type = cand_eval_sweep_type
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
                            is_better_best = _is_lpf_candidate_better(
                                rl_cand, res_cand, st.best_rl_db, st.best_residual, target_rl_db
                            )
                        else:
                            oof_improved = is_oof_step and (
                                abs(oof_cand[2] - center_freq_mhz) < abs(oof_cur[2] - center_freq_mhz) - 0.1 * bandwidth_mhz
                            )
                            improved = oof_improved or (rl_cand > rl_cur + 0.05) or (res_cand < res_cur * 0.96)
                            tr_updated_by_rho = False
                            mesh_changed = _fidelity_changed(
                                cur_eval_delta_s, cur_eval_sweep_type, cand_eval_delta_s, cand_eval_sweep_type
                            )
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
                                        B_phys = _build_calibrated_initial_jacobian()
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
                                    jacobian_note = (
                                        f"（网格/扫频档位切换 ΔS={cur_eval_delta_s}→{cand_eval_delta_s}, "
                                        f"{cur_eval_sweep_type}→{cand_eval_sweep_type}，已跳过割线更新防污染）"
                                    )
                                elif step_norm > 1e-5:
                                    jacobian_note = f"（CME RMSE={max(rmse_cur, rmse_cand):.3f}>0.18，已跳过雅可比更新）"

                            tol_cand = _compute_tol_report(B, aux_cand)
                            yield_promoted = (
                                is_centering_step
                                and aux_cand["bpf_ok"]
                                and tol_cand is not None
                                and float(tol_cand["worst_case_rl_db"]) > best_worst_case_rl + 0.10
                            )
                            if yield_promoted:
                                st.used_design_centering = True
                                improved = True

                            fidelity_upgraded = (
                                (cand_eval_delta_s < cur_eval_delta_s - 0.004)
                                or (cur_eval_sweep_type == "Fast" and cand_eval_sweep_type == "Interpolating")
                            )
                            severe_fidelity_degradation = bool(
                                fidelity_upgraded
                                and not improved
                                and (
                                    res_cand > max(0.45, 1.45 * res_cur)
                                    or rl_cand < rl_cur - 2.2
                                    or il_cand > max(10.0, il_cur + 4.5)
                                    or (oof_cand[0] and not oof_cur[0])
                                    or rmse_cand > 0.18
                                )
                            )
                            if improved or (fidelity_upgraded and not severe_fidelity_degradation):
                                x_cur = x_cand
                                rl_cur, il_cur, res_cur, xc_cur = rl_cand, il_cand, res_cand, xc_cand
                                rmse_cur, oof_cur, aux_cur = rmse_cand, oof_cand, aux_cand
                                cur_eval_delta_s = cand_eval_delta_s
                                cur_eval_sweep_type = cand_eval_sweep_type
                                prev_delta_s = cand_eval_delta_s
                                prev_sweep_type = cand_eval_sweep_type
                                if fidelity_upgraded and not improved:
                                    jacobian_note += "（已切至高保真网格重设基线）"
                                    tr_state = TrustRegionState(
                                        trust_radius=max(0.25, min(tr_state.trust_radius, 0.85)),
                                        lam=min(4.0, max(tr_state.lam, 0.25)),
                                        stagnation_count=tr_state.stagnation_count,
                                    )
                                elif not tr_updated_by_rho:
                                    tr_state = TrustRegionState(
                                        trust_radius=min(1.35, tr_state.trust_radius * 1.15),
                                        lam=max(0.03, tr_state.lam * 0.75),
                                        stagnation_count=0,
                                    )
                            else:
                                if severe_fidelity_degradation:
                                    jacobian_note += "（高保真候选严重恶化，已拒绝污染基线并收缩信赖域）"
                                if not tr_updated_by_rho:
                                    tr_state = TrustRegionState(
                                        trust_radius=max(0.25, tr_state.trust_radius * (0.50 if severe_fidelity_degradation else 0.55)),
                                        lam=min(4.0, max(0.35 if severe_fidelity_degradation else 0.03, tr_state.lam * 2.5)),
                                        stagnation_count=tr_state.stagnation_count + 1,
                                    )
                            is_better_best = (
                                yield_promoted
                                or rl_cand > st.best_rl_db
                                or (abs(rl_cand - st.best_rl_db) < 0.05 and res_cand < st.best_residual)
                                or (
                                    rl_cand >= target_rl_db
                                    and _needs_verification(best_eval_delta_s, best_eval_sweep_type)
                                )
                            )

                            if aux_cand["bpf_ok"] != best_bpf_ok:
                                is_better_best = aux_cand["bpf_ok"]

                        if is_better_best:
                            x_best = x_cand.copy()
                            st.best_rl_db = rl_cand
                            st.best_il_db = il_cand
                            st.best_residual = res_cand
                            st.best_vars_mm = dict(cand_vars)
                            st.best_payload = copy.deepcopy(cand_payload)
                            st.best_s2p_path = s2p_cand
                            st.best_s_params = sp_cand
                            best_bpf_ok = aux_cand["bpf_ok"]
                            best_eval_delta_s = cand_eval_delta_s
                            best_eval_sweep_type = cand_eval_sweep_type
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
                                    + verified_fine_note
                                    + ("已接受新步长" if improved else "未优于当前点，已调整阻尼/搜索方向")
                                    + jacobian_note
                                ),
                                s2p_path=s2p_cand,
                                worst_case_rl_db=float(tol_cand["worst_case_rl_db"]) if tol_cand else None,
                                adjoint_cols_updated=len(adj_updated),
                            )
                        )
                        write_json_atomic(job_dir / "planar_asm_state.json", st.to_dict())

                        if (not eff_two_stage or in_stage2) and _best_is_converged():
                            if _needs_verification(best_eval_delta_s, best_eval_sweep_type):
                                _verify_best_fine(f"{it}b", history_iteration=it)
                            if _best_is_converged():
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
                            sweep_type="Interpolating",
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
                        best_bpf_ok = aux_fin["bpf_ok"]
                        best_eval_delta_s = FINE_VERIFY_MAX_DELTA_S
                        best_eval_sweep_type = "Interpolating"
                        cur_eval_delta_s = FINE_VERIFY_MAX_DELTA_S
                        cur_eval_sweep_type = "Interpolating"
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
                        terminal_status = "converged" if best_bpf_ok else "completed"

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
                        rb_suffix = "ASM_EqWall_rb" if eq_last_built else "ASM_Full_rb"
                        rb_script, rb_dname = _write_build_script(
                            rb_payload,
                            rb_vars,
                            design_suffix=rb_suffix,
                            max_delta_s=0.01,
                            max_passes=14,
                            script_name="build_rollback_best.py",
                            sweep_type="Interpolating",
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
                        final_is_converged = (
                            _is_lpf_converged(st.best_rl_db, st.best_residual, target_rl_db)
                            if is_lpf
                            else best_bpf_ok
                        )
                        if final_is_converged and _needs_verification(
                            best_eval_delta_s, best_eval_sweep_type
                        ):
                            _verify_best_fine(f"{max_iterations + 1}b", history_iteration=max_iterations + 1)
                            final_is_converged = (
                                _is_lpf_converged(st.best_rl_db, st.best_residual, target_rl_db)
                                if is_lpf
                                else best_bpf_ok
                            )
                        terminal_status = "converged" if final_is_converged else "completed"
                        reject_suffix = (
                            "（注：输入 RL 达标，但未通过 S22 双端口匹配、插损或失谐强校验，拒判收敛。）"
                            if (not is_lpf and not final_is_converged and st.best_rl_db >= target_rl_db)
                            else ""
                        )
                        terminal_message = (
                            f"自动闭环完成（共 {eval_count} 次仿真，最优 RL={st.best_rl_db:.2f} dB，IL={st.best_il_db:.2f} dB）。"
                            f"{reject_suffix}"
                        )

                    if not is_lpf and terminal_status == "converged" and (
                        not best_bpf_ok or _needs_verification(best_eval_delta_s, best_eval_sweep_type)
                    ):
                        terminal_status = "completed"
                        terminal_message = "最优解未通过双端口通带、插损、失谐及细网格终验。"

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
        return build_planar_asm_report(st_dict)


planar_asm_manager = PlanarAutoAsmManager()
