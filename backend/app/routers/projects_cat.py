"""Decoupled FastAPI Router for CAT/VNA Tuning & Managed Project Workspace CRUD (Wave B3).

Extracted cleanly from ``backend/app/main.py`` with 100% identical paths & schemas:
  * GET  /api/v1/cat/devices
  * GET  /api/v1/cat/dialects
  * POST /api/v1/cat/session/start
  * GET  /api/v1/cat/session/{session_id}
  * POST /api/v1/cat/session/{session_id}/step
  * POST /api/v1/cat/session/{session_id}/auto-tune
  * POST /api/v1/cat/session/{session_id}/stop
  * GET  /api/v1/projects
  * GET  /api/v1/projects/{project_id}
  * POST /api/v1/projects/{project_id}/save
  * GET  /api/v1/projects/{project_id}/revisions
  * DELETE /api/v1/projects/{project_id}
"""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import Field, model_validator

from app.core.matrix import CouplingMatrix, to_topology_graph_dict
from app.core.response import simulate_coupling_matrix
from app.schemas import (
    ApiEnvelope,
    CatAutoTuneRequest,
    CatStartSessionRequest,
    CatStepRequest,
    CouplingMatrixResult,
    Diagnostics,
    FiniteFloat,
    MatrixSignatureSchema,
    StrictBaseModel,
    TopologyGraph,
)
from app.services.cat_vna import (
    CatSession,
    NanoVnaSerialVna,
    PyVisaScpiVna,
    cat_manager,
    discover_vna_devices,
    list_vna_dialects,
)
from app.services.scpi_vna import (
    DEFAULT_SCPI_TCP_PORT,
    TcpSocketScpiVna,
    capture_scpi_vna_s2p,
    probe_scpi_vna,
)

router = APIRouter(tags=["projects-cat"])


def serialize_coupling_matrix(cm: CouplingMatrix) -> CouplingMatrixResult:
    sig = cm.signature()
    graph = TopologyGraph.model_validate(to_topology_graph_dict(cm))
    return CouplingMatrixResult(
        order=cm.order,
        topology=cm.topology,
        node_labels=list(cm.node_labels),
        matrix=[[float(v) for v in row] for row in cm.matrix],
        provenance=list(cm.provenance),
        signature=MatrixSignatureSchema(
            order=sig.order,
            core_eigenvalues=list(sig.core_eigenvalues),
            full_eigenvalues=list(sig.full_eigenvalues),
            io_norm_sq=list(sig.io_norm_sq),
            port_self_couplings=list(sig.port_self_couplings),
            m_sl=sig.m_sl,
            port_spectral_weights=[list(w) for w in sig.port_spectral_weights],
            abs_nonzero_multiset=list(sig.abs_nonzero_multiset),
            graph_hash=sig.graph_hash,
        ),
        topology_graph=graph,
    )


def _serialize_cat_session(session: CatSession) -> dict[str, Any]:
    with session.lock:
        assert session.last_diagnosis is not None and session.last_frame is not None
        diag = session.last_diagnosis
        frame = session.last_frame
        floor = 1e-12
        ideal_sim = simulate_coupling_matrix(
            session.ideal_cm,
            center_freq_mhz=session.center_freq_mhz,
            bandwidth_mhz=session.bandwidth_mhz,
            freq_mhz=frame.freq_mhz,
            unloaded_q=session.unloaded_q_ref,
        )
        if isinstance(session.vna, PyVisaScpiVna):
            vna_dialect = session.vna.dialect.vendor_id
            cal_active = session.calibration_active
            binary_real64 = session.vna.binary_real64_active
        elif isinstance(session.vna, TcpSocketScpiVna):
            vna_dialect = session.vna.dialect.vendor_id
            cal_active = session.calibration_active
            binary_real64 = False
        elif isinstance(session.vna, NanoVnaSerialVna):
            vna_dialect = "nanovna_serial"
            cal_active = session.calibration_active
            binary_real64 = False
        else:
            vna_dialect = "virtual"
            cal_active = True
            binary_real64 = False
        is_virtual = vna_dialect == "virtual"
        supports_s22 = bool(
            getattr(
                session.vna,
                "supports_s22",
                getattr(getattr(session.vna, "dialect", None), "supports_s22", True),
            )
        )
        return {
            "session_id": session.session_id,
            "device_resource": session.device_resource,
            "vna_dialect": vna_dialect,
            "is_virtual": is_virtual,
            "supports_s22": supports_s22,
            "can_undo": len(session.undo_stack) > 0,
            "best_step": session.best_step,
            "best_rl_db": session.best_rl_db if session.best_rl_db > -900.0 else None,
            "tracked_screw_positions": {
                sc.screw_id: round(float(session.tracked_screw_positions[i]), 3)
                for i, sc in enumerate(session.screws)
            },
            "calibration_active": cal_active,
            "sweep_points": session.sweep_points,
            "binary_real64": binary_real64,
            "deembed_active": session.deembed_active,
            "port1_delay_ps": session.port1_delay_ps,
            "port2_delay_ps": session.port2_delay_ps,
            "step": session.step,
            "strategy": session.strategy,
            "target_rl_db": session.target_rl_db,
            "stop_requested": session.stop_requested,
            "frame_latency_ms": round(session.last_frame_latency_ms, 2),
            "selected_group": diag.selected_group,
            "current_passband_rl_db": diag.current_passband_rl_db,
            "predicted_next_rl_db": diag.predicted_next_rl_db,
            "predicted_rl_gain_db": diag.predicted_rl_gain_db,
            "matrix_error_norm": diag.matrix_error_norm,
            "max_freq_error_mhz": diag.max_freq_error_mhz,
            "max_coupling_error_pct": diag.max_coupling_error_pct,
            "converged": diag.converged,
            "freq_mhz": frame.freq_mhz.tolist(),
            "measured_s11_db": (20.0 * np.log10(np.maximum(np.abs(frame.s11), floor))).tolist(),
            "measured_s21_db": (20.0 * np.log10(np.maximum(np.abs(frame.s21), floor))).tolist(),
            "ideal_s11_db": ideal_sim.s11_db.tolist(),
            "ideal_s21_db": ideal_sim.s21_db.tolist(),
            "extracted_matrix": serialize_coupling_matrix(diag.extracted_matrix).model_dump(),
            "guidance": [
                {
                    "screw_id": g.screw_id,
                    "kind": g.kind,
                    "label": g.label,
                    "row": g.row,
                    "col": g.col,
                    "ideal_value": g.ideal_value,
                    "extracted_value": g.extracted_value,
                    "delta_value": g.delta_value,
                    "error_display": g.error_display,
                    "recommended_turns": round(g.recommended_turns, 4),
                    "recommended_mm": round(g.recommended_mm, 3),
                    "screw_spec": g.screw_spec,
                    "thread_pitch_mm": g.thread_pitch_mm,
                    "action_text": g.action_text,
                    "direction": g.direction,
                    "priority": g.priority,
                    "in_tolerance": g.in_tolerance,
                    "limit_hit": g.limit_hit,
                }
                for g in diag.guidance
            ],
            "history": list(session.history),
        }


@router.get("/api/v1/cat/devices", response_model=ApiEnvelope[list[dict]])
def api_cat_devices() -> ApiEnvelope[list[dict]]:
    """List available VNA instruments (PyVISA SCPI hardware + built-in Virtual VNA)."""
    t0 = time.perf_counter()
    return ApiEnvelope(
        ok=True,
        data=discover_vna_devices(),
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.get("/api/v1/cat/dialects", response_model=ApiEnvelope[list[dict]])
def api_cat_dialects() -> ApiEnvelope[list[dict]]:
    """List supported multi-vendor hardware VNA SCPI command dialects."""
    return ApiEnvelope(ok=True, data=list_vna_dialects())


class ScpiVnaProbeRequest(StrictBaseModel):
    host: str = Field(..., min_length=1, max_length=253)
    port: int = Field(default=DEFAULT_SCPI_TCP_PORT, ge=1, le=65535)
    timeout_s: FiniteFloat = Field(default=2.5, ge=0.2, le=15.0)
    vendor_dialect: str | None = None


class ScpiVnaCaptureRequest(StrictBaseModel):
    host: str = Field(..., min_length=1, max_length=253)
    port: int = Field(default=DEFAULT_SCPI_TCP_PORT, ge=1, le=65535)
    timeout_s: FiniteFloat = Field(default=8.0, ge=0.5, le=30.0)
    vendor_dialect: str | None = None
    f_start_mhz: FiniteFloat | None = Field(default=None, gt=0.0, le=3e5)
    f_stop_mhz: FiniteFloat | None = Field(default=None, gt=0.0, le=3e5)
    num_points: int | None = Field(default=None, ge=11, le=1601)
    fmt: Literal["ri", "ma", "db"] = "ri"
    name: str = Field(default="vna_tcp_capture", min_length=1, max_length=80)

    @model_validator(mode="after")
    def _check_sweep_bounds(self) -> ScpiVnaCaptureRequest:
        args = (self.f_start_mhz, self.f_stop_mhz, self.num_points)
        if any(a is not None for a in args) and not all(a is not None for a in args):
            raise ValueError(
                "Partial sweep bounds: specify f_start_mhz, f_stop_mhz, and num_points together or omit all three."
            )
        if self.f_start_mhz is not None and self.f_stop_mhz is not None:
            if self.f_stop_mhz <= self.f_start_mhz:
                raise ValueError("f_stop_mhz must be strictly greater than f_start_mhz.")
        return self


@router.post("/api/v1/vna/scpi/probe", response_model=ApiEnvelope[dict])
def api_vna_scpi_probe(req: ScpiVnaProbeRequest) -> ApiEnvelope[dict]:
    """Zero-dependency raw TCP SCPI probe (*IDN? + vendor auto-detect + cal state, Port 5025)."""
    t0 = time.perf_counter()
    try:
        info = probe_scpi_vna(
            req.host,
            req.port,
            timeout_s=req.timeout_s,
            vendor_dialect=req.vendor_dialect,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (OSError, RuntimeError) as exc:
        raise HTTPException(status_code=502, detail=f"无法连接 SCPI 矢网 ({req.host}:{req.port}): {exc}") from exc
    return ApiEnvelope(
        ok=True,
        data=info,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/vna/scpi/capture", response_model=ApiEnvelope[dict])
def api_vna_scpi_capture(req: ScpiVnaCaptureRequest) -> ApiEnvelope[dict]:
    """Capture a 2-port S-parameter frame over raw TCP SCPI and return Touchstone .s2p text."""
    t0 = time.perf_counter()
    try:
        captured = capture_scpi_vna_s2p(
            req.host,
            req.port,
            f_start_mhz=req.f_start_mhz,
            f_stop_mhz=req.f_stop_mhz,
            num_points=req.num_points,
            vendor_dialect=req.vendor_dialect,
            timeout_s=req.timeout_s,
            fmt=req.fmt,
            name=req.name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (OSError, RuntimeError) as exc:
        raise HTTPException(status_code=502, detail=f"SCPI 矢网抓帧失败 ({req.host}:{req.port}): {exc}") from exc
    return ApiEnvelope(
        ok=True,
        data=captured,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/cat/session/start", response_model=ApiEnvelope[dict])
def api_cat_start(req: CatStartSessionRequest) -> ApiEnvelope[dict]:
    """Start a live CAT tuning session on a severely detuned Virtual VNA."""
    t0 = time.perf_counter()
    try:
        cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), req.topology)
        session = cat_manager.start_virtual_session(
            ideal_cm=cm,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            target_rl_db=req.target_rl_db,
            strategy=req.strategy,
            detune_severity_pct=req.detune_severity_pct,
            unloaded_q=req.unloaded_q,
            noise_db=req.noise_db,
            seed=req.seed,
            device_resource=req.device_resource,
            vendor_dialect=req.vendor_dialect,
            tuning_screw_diameters_mm=req.tuning_screw_diameters_mm,
            iris_screw_diameters_mm=req.iris_screw_diameters_mm,
            sweep_points=req.sweep_points,
            use_binary_real64=req.use_binary_real64,
            port1_delay_ps=req.port1_delay_ps,
            port2_delay_ps=req.port2_delay_ps,
            fixture_left_s2p=req.fixture_left_s2p,
            fixture_right_s2p=req.fixture_right_s2p,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (OSError, RuntimeError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=_serialize_cat_session(session),
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.get("/api/v1/cat/session/{session_id}", response_model=ApiEnvelope[dict])
def api_cat_get(session_id: str) -> ApiEnvelope[dict]:
    """Read current state of an active CAT tuning session."""
    session = cat_manager.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"CAT session '{session_id}' not found")
    return ApiEnvelope(ok=True, data=_serialize_cat_session(session))


@router.post("/api/v1/cat/session/{session_id}/step", response_model=ApiEnvelope[dict])
def api_cat_step(session_id: str, req: CatStepRequest) -> ApiEnvelope[dict]:
    """Apply recommended (or manual) screw turns and capture the next VNA + CME frame."""
    t0 = time.perf_counter()
    try:
        session = cat_manager.step_session(session_id, manual_turns=req.manual_turns)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (OSError, RuntimeError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=_serialize_cat_session(session),
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/cat/session/{session_id}/auto-tune", response_model=ApiEnvelope[dict])
def api_cat_auto_tune(session_id: str, req: CatAutoTuneRequest) -> ApiEnvelope[dict]:
    """Run closed-loop autonomous blind tuning until target RL is met or max_steps reached."""
    t0 = time.perf_counter()
    try:
        session = cat_manager.auto_tune_session(
            session_id, max_steps=req.max_steps, resume=req.resume
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (OSError, RuntimeError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=_serialize_cat_session(session),
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/cat/session/{session_id}/stop", response_model=ApiEnvelope[dict])
def api_cat_stop(session_id: str) -> ApiEnvelope[dict]:
    """Interrupt an active CAT auto-tuning session cleanly."""
    if not cat_manager.request_stop(session_id):
        raise HTTPException(status_code=404, detail=f"CAT session '{session_id}' not found")
    return ApiEnvelope(ok=True, data={"session_id": session_id, "stop_requested": True})


@router.post("/api/v1/cat/session/{session_id}/undo", response_model=ApiEnvelope[dict])
def api_cat_undo(session_id: str) -> ApiEnvelope[dict]:
    """Roll back the previous CAT step (restores virtual VNA or returns reverse-turn guidance)."""
    t0 = time.perf_counter()
    try:
        session, reverse_turns = cat_manager.undo_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    payload = _serialize_cat_session(session)
    payload["reverse_turns"] = reverse_turns
    return ApiEnvelope(
        ok=True,
        data=payload,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.get("/api/v1/cat/session/{session_id}/export-s2p", response_model=ApiEnvelope[dict])
def api_cat_export_s2p(session_id: str) -> ApiEnvelope[dict]:
    """Export the latest measured CAT VNA sweep as Touchstone v1.0 .s2p for CME / archival."""
    t0 = time.perf_counter()
    try:
        filename, content = cat_manager.export_session_s2p(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data={"filename": filename, "content": content},
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.get("/api/v1/projects/workspace", response_model=ApiEnvelope[dict])
def api_projects_workspace_get() -> ApiEnvelope[dict]:
    """Return current active projects/exports directory paths."""
    from app.runtime_paths import get_data_root, get_exports_dir, get_projects_dir

    projects_dir = get_projects_dir()
    projects_dir.mkdir(parents=True, exist_ok=True)
    return ApiEnvelope(
        ok=True,
        data={
            "projects_dir": str(projects_dir),
            "exports_dir": str(get_exports_dir()),
            "data_root": str(get_data_root()),
        },
    )


@router.post("/api/v1/projects/workspace", response_model=ApiEnvelope[dict])
def api_projects_workspace_set(payload: dict[str, Any]) -> ApiEnvelope[dict]:
    """Hot-switch and persist the active managed projects workspace folder."""
    from app.runtime_paths import get_exports_dir, set_projects_dir
    from app.services.project_workspace import list_managed_projects

    raw_dir = str(payload.get("projects_dir") or "").strip()
    try:
        resolved = set_projects_dir(raw_dir)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to configure projects directory: {exc}") from exc
    return ApiEnvelope(
        ok=True,
        data={
            "projects_dir": str(resolved),
            "exports_dir": str(get_exports_dir()),
            "projects": list_managed_projects(),
        },
    )


@router.get("/api/v1/projects", response_model=ApiEnvelope[list[dict]])
def api_projects_list() -> ApiEnvelope[list[dict]]:
    """List all managed projects under projects/<project_id>/ with structure/data inventory."""
    from app.services.project_workspace import list_managed_projects

    return ApiEnvelope(ok=True, data=list_managed_projects())


@router.get("/api/v1/projects/{project_id}", response_model=ApiEnvelope[dict])
def api_project_load(project_id: str) -> ApiEnvelope[dict]:
    """Load a managed project's full structure + data bundle."""
    from app.services.project_workspace import load_managed_project

    try:
        bundle = load_managed_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to delete project: {exc}") from exc
    return ApiEnvelope(ok=True, data=bundle)


@router.post("/api/v1/projects/{project_id}/save", response_model=ApiEnvelope[dict])
def api_project_save(project_id: str, payload: dict[str, Any]) -> ApiEnvelope[dict]:
    """Save a project split cleanly into structure/ and data/ directories."""
    from app.services.project_workspace import save_managed_project

    try:
        artifacts = payload.get("artifacts") if isinstance(payload.get("artifacts"), dict) else None
        bundle_in = payload.get("bundle") if isinstance(payload.get("bundle"), dict) else payload
        manifest = save_managed_project(project_id, bundle_in, artifacts=artifacts)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except TypeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save project: {exc}") from exc
    return ApiEnvelope(ok=True, data=manifest)


@router.get("/api/v1/projects/{project_id}/revisions", response_model=ApiEnvelope[list[dict]])
def api_project_revisions(project_id: str) -> ApiEnvelope[list[dict]]:
    """List immutable HFSS/engineering revision snapshots saved under projects/<project_id>/revisions/."""
    from app.services.project_workspace import list_project_revisions

    try:
        revs = list_project_revisions(project_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(ok=True, data=revs)


@router.delete("/api/v1/projects/{project_id}", response_model=ApiEnvelope[dict])
def api_project_delete(project_id: str) -> ApiEnvelope[dict]:
    """Delete a managed project directory."""
    from app.services.project_workspace import delete_managed_project

    try:
        delete_managed_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to delete project: {exc}") from exc
    return ApiEnvelope(ok=True, data={"project_id": project_id, "deleted": True})
