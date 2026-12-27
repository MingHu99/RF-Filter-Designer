"""Persistent job state model for the coaxial HFSS Auto-ASM engine."""

from __future__ import annotations

import copy
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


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
        }
