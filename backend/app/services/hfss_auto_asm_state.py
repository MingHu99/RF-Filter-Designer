"""Persistent job state model for the coaxial HFSS Auto-ASM engine."""

from __future__ import annotations

import copy
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

ACTIVE_JOB_STATUSES = ("starting", "running", "verifying_full")
AUTO_ASM_STATE_FILENAME = "auto_asm_state.json"
JOB_LEASE_FILENAME = ".job_lease.json"
DEFAULT_LEASE_STALE_SEC = 7200.0
LEASE_GRACE_SEC = 120.0


@dataclass
class AutoAsmJobState:
    job_id: str
    job_dir: Path
    status: str = "starting"
    stage: str = "initializing"
    message: str = "正在初始化独立 HFSS COM 引擎..."
    mode: str = "design_screwless"
    half_symmetry: bool = False
    symmetry_mode: str = "none"
    target_rl_db: float = 20.0
    max_iterations: int = 6
    iteration: int = 0
    converged: bool = False
    active_vars: list[str] = field(default_factory=list)
    best_iter: int | None = None
    best_rl_db: float | None = None
    best_err_norm: float | None = None
    best_design: dict[str, Any] | None = None
    best_payload: dict[str, Any] | None = None
    best_s2p_path: str | None = None
    writeback_result: dict[str, Any] | None = None
    project_path: str | None = None
    freq_mhz: list[float] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    full_verify_result: dict[str, Any] | None = None
    tolerance_margin_report: dict[str, Any] | None = None
    used_adjoint_derivatives: bool = False
    used_design_centering: bool = False
    diagnostics_warnings: list[str] = field(default_factory=list)
    escalated_iris_indices: list[int] = field(default_factory=list)
    resumed_from: str | None = None
    error: str | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    stop_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "job_dir": str(self.job_dir),
            "status": self.status,
            "stage": self.stage,
            "message": self.message,
            "mode": self.mode,
            "half_symmetry": self.half_symmetry,
            "symmetry_mode": self.symmetry_mode,
            "target_rl_db": self.target_rl_db,
            "max_iterations": self.max_iterations,
            "iteration": self.iteration,
            "converged": self.converged,
            "active_vars": list(self.active_vars),
            "best_iter": self.best_iter,
            "best_rl_db": self.best_rl_db,
            "best_err_norm": self.best_err_norm,
            "best_design": copy.deepcopy(self.best_design),
            "best_payload": copy.deepcopy(self.best_payload),
            "best_s2p_path": self.best_s2p_path,
            "writeback_result": copy.deepcopy(self.writeback_result),
            "project_path": self.project_path,
            "freq_mhz": list(self.freq_mhz),
            "history": copy.deepcopy(self.history),
            "full_verify_result": copy.deepcopy(self.full_verify_result),
            "tolerance_margin_report": copy.deepcopy(self.tolerance_margin_report),
            "used_adjoint_derivatives": self.used_adjoint_derivatives,
            "used_design_centering": self.used_design_centering,
            "diagnostics_warnings": list(self.diagnostics_warnings),
            "escalated_iris_indices": list(self.escalated_iris_indices),
            "resumed_from": self.resumed_from,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


def _pid_is_alive(pid: int) -> bool:
    """Return True when an OS process with ``pid`` currently exists."""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            process_query_limited_information = 0x1000
            still_active = 259
            handle = ctypes.windll.kernel32.OpenProcess(
                process_query_limited_information, False, int(pid)
            )
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == still_active
                return True
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def is_auto_asm_lease_active(
    job_dir: Path,
    *,
    now: float | None = None,
    stale_sec: float = DEFAULT_LEASE_STALE_SEC,
) -> bool:
    """Return True if the job dir still has a live (or within grace window) job lease."""
    lease_path = job_dir / JOB_LEASE_FILENAME
    if not lease_path.is_file():
        return False
    current = time.time() if now is None else float(now)
    try:
        data = json.loads(lease_path.read_text(encoding="utf-8"))
        pid = int(data.get("pid", 0))
        updated_at = float(data.get("updated_at", data.get("started_at", 0.0)))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        # Unreadable lease file is treated conservatively as active only while fresh.
        try:
            age = max(0.0, current - lease_path.stat().st_mtime)
        except OSError:
            return False
        return age < min(LEASE_GRACE_SEC, float(stale_sec))
    if pid > 0 and _pid_is_alive(pid):
        return True
    age = max(0.0, current - updated_at)
    if age < min(LEASE_GRACE_SEC, float(stale_sec)):
        return True
    if age >= float(stale_sec):
        try:
            lease_path.unlink(missing_ok=True)
        except OSError:
            pass
    return False


def _write_state_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def recover_stale_auto_asm_state(
    job_dir: Path,
    *,
    now: float | None = None,
    stale_lease_sec: float = DEFAULT_LEASE_STALE_SEC,
    reason: str = "backend_restart_interrupted",
) -> dict[str, Any] | None:
    """Heal one stale on-disk Auto-ASM job whose status is still active after a restart.

    A job is considered stale only when its persisted status is in
    ``starting/running/verifying_full`` AND it has no active lease/process. Returns the
    recovered state dict, or None when the job was not stale/not present.
    """
    state_path = job_dir / AUTO_ASM_STATE_FILENAME
    if not state_path.is_file():
        return None
    try:
        doc = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(doc, dict):
        return None
    status = str(doc.get("status") or "").strip().lower()
    if status not in ACTIVE_JOB_STATUSES:
        return None
    if is_auto_asm_lease_active(job_dir, now=now, stale_sec=stale_lease_sec):
        return None
    finished_ts = time.time() if now is None else float(now)
    updated = dict(doc)
    updated["status"] = "interrupted"
    updated["previous_status"] = status
    updated["finished_at"] = finished_ts
    updated["message"] = (
        "后端重启后检测到任务仍停留在活动状态且无活动进程/租约，已自动标记为 interrupted；"
        "历史结果已保留，可查看状态或重新断点续跑。"
    )
    if not updated.get("error"):
        updated["error"] = reason
    try:
        _write_state_json_atomic(state_path, updated)
    except OSError:
        return None
    return updated


def recover_stale_auto_asm_states(
    exports_root: Path | None = None,
    *,
    active_job_ids: Iterable[str] = (),
    now: float | None = None,
    stale_lease_sec: float = DEFAULT_LEASE_STALE_SEC,
) -> list[dict[str, Any]]:
    """Scan ``exports_root`` and heal all stale active Auto-ASM jobs after a backend restart."""
    if exports_root is None:
        from bridge_em.hfss_storage import get_hfss_jobs_root

        root = Path(get_hfss_jobs_root())
    else:
        root = Path(exports_root)
    if not root.is_dir():
        return []
    protected = {str(jid) for jid in active_job_ids if str(jid)}
    recovered: list[dict[str, Any]] = []
    for job_dir in sorted(root.iterdir()):
        if not job_dir.is_dir() or job_dir.is_symlink():
            continue
        if job_dir.name in protected:
            continue
        doc = recover_stale_auto_asm_state(
            job_dir,
            now=now,
            stale_lease_sec=stale_lease_sec,
        )
        if doc is not None:
            recovered.append(doc)
    return recovered
