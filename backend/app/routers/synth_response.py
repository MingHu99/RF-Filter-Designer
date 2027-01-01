"""Synthesis, topology transformation, frequency response, diplexer, and WebSocket live-tuning routes."""

from __future__ import annotations

import asyncio
import hmac
import json
import math
import os
import re
import time
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect

from app.core.benchmarks import get_benchmark_by_id, load_golden_benchmarks
from app.core.diplexer import DiplexerChannelSpec, synthesize_diplexer
from app.core.matrix import CouplingMatrix, shift_matrix, sign_change
from app.core.response import SimulationResult, simulate_coupling_matrix
from app.core.synth import synthesize_coupling_matrix, transform_topology
from app.routers.projects_cat import serialize_coupling_matrix as _serialize_matrix
from app.schemas import (
    ApiEnvelope,
    BenchmarkCase,
    ComplexPoint,
    CouplingMatrixResult,
    CustomTopologyRequest,
    Diagnostics,
    DiplexerRequest,
    DiplexerResponseData,
    FrequencyResponse,
    Matrix2SRequest,
    PolynomialSummary,
    SynthesizeRequest,
    SynthesizeResponseData,
    TopologyTransformRequest,
    TouchstoneExportData,
    TouchstoneExportRequest,
)
from app.services.topology_library import load_topology_library
from app.services.touchstone import export_touchstone_s2p_string

router = APIRouter()


def _serialize_response(sim: SimulationResult) -> FrequencyResponse:
    return FrequencyResponse(
        freq_mhz=sim.freq_mhz.tolist(),
        omega_norm=sim.omega_norm.tolist(),
        s11_db=sim.s11_db.tolist(),
        s21_db=sim.s21_db.tolist(),
        s22_db=(20.0 * np.log10(np.maximum(np.abs(sim.s22), 1e-15))).tolist(),
        s11_re=sim.s11.real.tolist(),
        s11_im=sim.s11.imag.tolist(),
        s21_re=sim.s21.real.tolist(),
        s21_im=sim.s21.imag.tolist(),
        s11_phase_deg=sim.s11_phase_deg.tolist(),
        s21_phase_deg=sim.s21_phase_deg.tolist(),
        group_delay_ns=sim.group_delay_ns.tolist(),
    )


@router.get("/api/benchmarks", response_model=list[BenchmarkCase])
def list_benchmarks() -> list[BenchmarkCase]:
    """Return all Cameron golden benchmark cases."""
    return load_golden_benchmarks()


@router.get("/api/benchmarks/{benchmark_id}", response_model=BenchmarkCase)
def read_benchmark(benchmark_id: str) -> BenchmarkCase:
    """Return a single golden benchmark by id."""
    case = get_benchmark_by_id(benchmark_id)
    if case is None:
        raise HTTPException(status_code=404, detail=f"Benchmark '{benchmark_id}' not found")
    return case


@router.post("/api/v1/synth/matrix", response_model=ApiEnvelope[SynthesizeResponseData])
def api_synthesize_matrix(req: SynthesizeRequest) -> ApiEnvelope[SynthesizeResponseData]:
    """Synthesize coupling matrix + characteristic polynomials + frequency response."""
    t0 = time.perf_counter()
    spec = req.spec
    tzs = [complex(z.real, z.imag) for z in spec.transmission_zeros]
    try:
        # Lowpass prototypes use fbw = 1.0 in simulate_coupling_matrix; match predistortion delta = 1 / Qu
        pre_f0 = 1.0 if spec.filter_type == "lowpass" else spec.center_freq_mhz
        pre_bw = 1.0 if spec.filter_type == "lowpass" else spec.bandwidth_mhz
        out = synthesize_coupling_matrix(
            order=spec.order,
            return_loss_db=spec.return_loss_db,
            transmission_zeros=tzs,
            topology=spec.topology,
            prototype=spec.prototype,
            stopband_attenuation_db=spec.stopband_attenuation_db,
            predistort_qu=req.predistort_qu,
            center_freq_mhz=pre_f0,
            bandwidth_mhz=pre_bw,
        )
        sim = simulate_coupling_matrix(
            out.matrix,
            center_freq_mhz=spec.center_freq_mhz,
            bandwidth_mhz=spec.bandwidth_mhz,
            num_points=req.num_points,
            span_factor=req.span_factor,
            unloaded_q=spec.unloaded_q,
            filter_type=spec.filter_type,
        )
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Unitarity residual when lossless
    unitarity_err = (
        float(np.max(np.abs(np.abs(sim.s11) ** 2 + np.abs(sim.s21) ** 2 - 1.0)))
        if spec.unloaded_q is None
        else 0.0
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    poly = out.polynomials
    poly_summary = PolynomialSummary(
        prototype=poly.prototype,
        eps=poly.eps,
        eps_r=poly.eps_r,
        reflection_zeros=[ComplexPoint(real=z.real, imag=z.imag) for z in poly.reflection_zeros],
        transmission_zeros=[
            ComplexPoint(real=z.real, imag=z.imag) for z in poly.transmission_zeros
        ],
        poles=[ComplexPoint(real=z.real, imag=z.imag) for z in poly.poles],
    )

    return ApiEnvelope(
        ok=True,
        data=SynthesizeResponseData(
            requested_topology=spec.topology,
            realized_topology=out.matrix.topology,
            target_met=out.target_met,
            max_s_error=out.max_s_error,
            matrix=_serialize_matrix(out.matrix),
            polynomials=poly_summary,
            response=_serialize_response(sim),
        ),
        diagnostics=Diagnostics(
            iterations=out.iterations,
            residual=unitarity_err,
            elapsed_ms=round(elapsed_ms, 3),
            warnings=list(out.warnings),
        ),
    )


@router.post("/api/v1/synth/topology", response_model=ApiEnvelope[CouplingMatrixResult])
def api_transform_topology(req: TopologyTransformRequest) -> ApiEnvelope[CouplingMatrixResult]:
    """Apply topology rotation, sign changes, or frequency shift to a coupling matrix."""
    t0 = time.perf_counter()
    try:
        cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), req.current_topology)
        transformed, warnings = transform_topology(cm, req.target_topology)
        if req.sign_change_nodes:
            transformed = sign_change(transformed, req.sign_change_nodes)
        if abs(req.shift_omega) > 0.0:
            transformed = shift_matrix(transformed, req.shift_omega)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ApiEnvelope(
        ok=True,
        data=_serialize_matrix(transformed),
        diagnostics=Diagnostics(
            elapsed_ms=round(elapsed_ms, 3),
            warnings=warnings,
        ),
    )


@router.post("/api/v1/response/matrix2s", response_model=ApiEnvelope[FrequencyResponse])
def api_matrix_to_s(req: Matrix2SRequest) -> ApiEnvelope[FrequencyResponse]:
    """Compute S-parameters and group delay from an arbitrary (N+2)x(N+2) coupling matrix."""
    t0 = time.perf_counter()
    try:
        cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
        sim = simulate_coupling_matrix(
            cm,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            num_points=req.num_points,
            span_factor=req.span_factor,
            unloaded_q=req.unloaded_q,
            filter_type=req.filter_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    unitarity_err = (
        float(np.max(np.abs(np.abs(sim.s11) ** 2 + np.abs(sim.s21) ** 2 - 1.0)))
        if req.unloaded_q is None
        else 0.0
    )
    return ApiEnvelope(
        ok=True,
        data=_serialize_response(sim),
        diagnostics=Diagnostics(
            residual=unitarity_err,
            elapsed_ms=round(elapsed_ms, 3),
        ),
    )


@router.post("/api/v1/export/touchstone", response_model=ApiEnvelope[TouchstoneExportData])
def api_export_touchstone(req: TouchstoneExportRequest) -> ApiEnvelope[TouchstoneExportData]:
    """Export simulated 2-port S-parameters as standard Touchstone .s2p text."""
    t0 = time.perf_counter()
    try:
        cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
        sim = simulate_coupling_matrix(
            cm,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            num_points=req.num_points,
            span_factor=req.span_factor,
            unloaded_q=req.unloaded_q,
            filter_type=req.filter_type,
        )
        text = export_touchstone_s2p_string(sim, name=req.name, fmt=req.fmt)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    safe_name = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in req.name).strip("_")
    filename = f"{safe_name or 'rf_filter'}.s2p"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ApiEnvelope(
        ok=True,
        data=TouchstoneExportData(filename=filename, content=text),
        diagnostics=Diagnostics(elapsed_ms=round(elapsed_ms, 3)),
    )


@router.post("/api/v1/synth/custom-topology", response_model=ApiEnvelope[SynthesizeResponseData])
def api_synth_custom_topology(req: CustomTopologyRequest) -> ApiEnvelope[SynthesizeResponseData]:
    """Synthesize coupling matrix for an arbitrary user-defined boolean sparsity mask."""
    t0 = time.perf_counter()
    spec = req.spec
    tzs = [complex(z.real, z.imag) for z in spec.transmission_zeros]
    try:
        pre_f0 = 1.0 if spec.filter_type == "lowpass" else spec.center_freq_mhz
        pre_bw = 1.0 if spec.filter_type == "lowpass" else spec.bandwidth_mhz
        out = synthesize_coupling_matrix(
            order=spec.order,
            return_loss_db=spec.return_loss_db,
            transmission_zeros=tzs,
            topology="custom",
            prototype=spec.prototype,
            stopband_attenuation_db=spec.stopband_attenuation_db,
            custom_mask=np.asarray(req.mask, dtype=bool),
            seed=req.seed,
            predistort_qu=req.predistort_qu,
            center_freq_mhz=pre_f0,
            bandwidth_mhz=pre_bw,
        )
        sim = simulate_coupling_matrix(
            out.matrix,
            center_freq_mhz=spec.center_freq_mhz,
            bandwidth_mhz=spec.bandwidth_mhz,
            num_points=req.num_points,
            span_factor=req.span_factor,
            unloaded_q=spec.unloaded_q,
            filter_type=spec.filter_type,
        )
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    poly = out.polynomials
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ApiEnvelope(
        ok=True,
        data=SynthesizeResponseData(
            requested_topology="custom",
            realized_topology=out.matrix.topology,
            target_met=out.target_met,
            max_s_error=out.max_s_error,
            matrix=_serialize_matrix(out.matrix),
            polynomials=PolynomialSummary(
                prototype=poly.prototype,
                eps=poly.eps,
                eps_r=poly.eps_r,
                reflection_zeros=[ComplexPoint(real=z.real, imag=z.imag) for z in poly.reflection_zeros],
                transmission_zeros=[
                    ComplexPoint(real=z.real, imag=z.imag) for z in poly.transmission_zeros
                ],
                poles=[ComplexPoint(real=z.real, imag=z.imag) for z in poly.poles],
            ),
            response=_serialize_response(sim),
        ),
        diagnostics=Diagnostics(
            iterations=out.iterations, elapsed_ms=round(elapsed_ms, 3), warnings=list(out.warnings)
        ),
    )


@router.get("/api/v1/topology/library", response_model=ApiEnvelope[dict])
def api_topology_library() -> ApiEnvelope[dict]:
    """Return the self-synthesized open topology library catalog."""
    t0 = time.perf_counter()
    lib = load_topology_library()
    return ApiEnvelope(
        ok=True,
        data=lib,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/diplexer/synthesize", response_model=ApiEnvelope[DiplexerResponseData])
def api_synthesize_diplexer(req: DiplexerRequest) -> ApiEnvelope[DiplexerResponseData]:
    """Synthesize and junction-compensate a 3-port star-junction diplexer."""
    t0 = time.perf_counter()
    try:
        c1 = DiplexerChannelSpec(
            order=req.ch1.order,
            center_freq_mhz=req.ch1.center_freq_mhz,
            bandwidth_mhz=req.ch1.bandwidth_mhz,
            return_loss_db=req.ch1.return_loss_db,
            transmission_zeros=tuple(complex(z.real, z.imag) for z in req.ch1.transmission_zeros),
            topology=req.ch1.topology,
            unloaded_q=req.ch1.unloaded_q,
        )
        c2 = DiplexerChannelSpec(
            order=req.ch2.order,
            center_freq_mhz=req.ch2.center_freq_mhz,
            bandwidth_mhz=req.ch2.bandwidth_mhz,
            return_loss_db=req.ch2.return_loss_db,
            transmission_zeros=tuple(complex(z.real, z.imag) for z in req.ch2.transmission_zeros),
            topology=req.ch2.topology,
            unloaded_q=req.ch2.unloaded_q,
        )
        res = synthesize_diplexer(
            c1, c2, optimize_junction=req.optimize_junction, num_points=req.num_points
        )
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    r = res.response
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ApiEnvelope(
        ok=True,
        data=DiplexerResponseData(
            ch1_matrix=_serialize_matrix(res.ch1_matrix),
            ch2_matrix=_serialize_matrix(res.ch2_matrix),
            junction_susceptance=res.junction_susceptance,
            freq_mhz=r.freq_mhz.tolist(),
            s11_db=r.s11_db.tolist(),
            s21_db=r.s21_db.tolist(),
            s31_db=r.s31_db.tolist(),
            s32_db=r.s32_db.tolist(),
            s22_db=r.s22_db.tolist(),
            s33_db=r.s33_db.tolist(),
            max_unitarity_error=r.max_unitarity_error,
            max_passivity_violation=r.max_passivity_violation,
            ch1_passband_rl_db=r.ch1_passband_rl_db,
            ch2_passband_rl_db=r.ch2_passband_rl_db,
            p2_port_rl_db=r.p2_port_rl_db,
            p3_port_rl_db=r.p3_port_rl_db,
            min_isolation_db=r.min_isolation_db,
        ),
        diagnostics=Diagnostics(
            iterations=res.iterations,
            residual=res.residual,
            elapsed_ms=round(elapsed_ms, 3),
        ),
    )


_WS_ALLOWED_ORIGIN_RE = re.compile(
    r"^(?:https?://(?:localhost|127\.0\.0\.1)(?::\d+)?|tauri://localhost|https?://tauri\.localhost)$",
    re.IGNORECASE,
)


def _is_ws_origin_allowed(origin: str) -> bool:
    if not origin:
        return True
    if _WS_ALLOWED_ORIGIN_RE.match(origin):
        return True
    extra_raw = os.environ.get("RF_CORS_ORIGINS", "")
    extra = {o.strip().rstrip("/").lower() for o in extra_raw.split(",") if o.strip()}
    return origin.rstrip("/").lower() in extra


@router.websocket("/ws/tune")
async def websocket_tune(websocket: WebSocket) -> None:
    """Real-time WebSocket channel supporting latency probe and live matrix tuning."""
    origin = (websocket.headers.get("origin") or "").strip()
    if origin and not _is_ws_origin_allowed(origin):
        await websocket.close(code=1008, reason="Forbidden Origin")
        return
    expected_token = os.environ.get("RF_API_TOKEN", "").strip()
    if expected_token:
        provided = (
            websocket.query_params.get("token")
            or websocket.headers.get("x-rf-auth")
            or ""
        ).strip()
        if not provided or not hmac.compare_digest(provided, expected_token):
            await websocket.close(code=1008, reason="Unauthorized")
            return
    await websocket.accept()

    send_lock = asyncio.Lock()
    sim_event = asyncio.Event()
    latest_sim_payload: dict[str, Any] | None = None

    async def _send_json_safe(msg: dict[str, Any]) -> bool:
        async with send_lock:
            try:
                await websocket.send_json(msg)
                return True
            except (WebSocketDisconnect, RuntimeError):
                return False

    async def _sim_worker() -> None:
        nonlocal latest_sim_payload
        try:
            while True:
                await sim_event.wait()
                sim_event.clear()
                payload = latest_sim_payload
                latest_sim_payload = None
                if payload is None:
                    continue

                t0 = time.perf_counter()
                try:
                    raw_mat = payload["matrix"]
                    mat_arr = np.asarray(raw_mat, dtype=np.float64)
                    if mat_arr.ndim != 2 or mat_arr.shape[0] != mat_arr.shape[1]:
                        raise ValueError("Coupling matrix must be a square 2D array.")
                    order_n = int(mat_arr.shape[0]) - 2
                    if order_n < 1 or order_n > 24:
                        raise ValueError(
                            f"Coupling matrix order {order_n} out of allowed bounds [1, 24]."
                        )
                    if not np.all(np.isfinite(mat_arr)):
                        raise ValueError("Coupling matrix contains non-finite values.")
                    center_freq_mhz = float(payload.get("center_freq_mhz", 2400.0))
                    bandwidth_mhz = float(payload.get("bandwidth_mhz", 100.0))
                    num_points = int(payload.get("num_points", 401))
                    span_factor = float(payload.get("span_factor", 3.0))
                    if not (math.isfinite(center_freq_mhz) and 1e-6 <= center_freq_mhz <= 1e9):
                        raise ValueError("center_freq_mhz must be finite and within [1e-6, 1e9].")
                    if not (math.isfinite(bandwidth_mhz) and 1e-6 <= bandwidth_mhz <= 1e9):
                        raise ValueError("bandwidth_mhz must be finite and within [1e-6, 1e9].")
                    if not (11 <= num_points <= 2001):
                        raise ValueError(
                            f"num_points={num_points} out of allowed bounds [11, 2001]."
                        )
                    if not (math.isfinite(span_factor) and 0.5 <= span_factor <= 20.0):
                        raise ValueError(
                            f"span_factor={span_factor} out of allowed bounds [0.5, 20.0]."
                        )
                    unloaded_q = payload.get("unloaded_q")
                    filter_type = str(payload.get("filter_type", "bandpass"))

                    def _run_ws_sim(
                        _mat: np.ndarray = mat_arr,
                        _f0: float = center_freq_mhz,
                        _bw: float = bandwidth_mhz,
                        _npts: int = num_points,
                        _sf: float = span_factor,
                        _qu: Any = unloaded_q,
                        _ft: str = filter_type,
                    ) -> dict[str, Any]:
                        cm = CouplingMatrix.from_array(_mat, "custom")
                        sim = simulate_coupling_matrix(
                            cm,
                            center_freq_mhz=_f0,
                            bandwidth_mhz=_bw,
                            num_points=_npts,
                            span_factor=_sf,
                            unloaded_q=_qu,
                            filter_type=_ft,
                        )
                        return _serialize_response(sim).model_dump()

                    sim_data = await asyncio.to_thread(_run_ws_sim)
                    # Latest-wins backpressure: if a newer simulate frame arrived while
                    # this sweep was computing, drop the superseded response immediately.
                    if latest_sim_payload is not None:
                        continue
                    sent = await _send_json_safe(
                        {
                            "type": "response",
                            "client_ts": payload.get("client_ts"),
                            "req_epoch": payload.get("req_epoch"),
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                            "data": sim_data,
                        }
                    )
                    if not sent:
                        return
                except (KeyError, ValueError, TypeError, np.linalg.LinAlgError) as exc:
                    if not await _send_json_safe(
                        {
                            "type": "error",
                            "req_epoch": payload.get("req_epoch"),
                            "detail": str(exc),
                        }
                    ):
                        return
                except Exception as exc:
                    # Never let unexpected numerical/runtime exceptions kill the worker silently
                    if not await _send_json_safe(
                        {
                            "type": "error",
                            "req_epoch": payload.get("req_epoch"),
                            "detail": f"Simulation error: {exc}",
                        }
                    ):
                        return
        except (asyncio.CancelledError, WebSocketDisconnect):
            return

    worker_task = asyncio.create_task(_sim_worker())
    try:
        while True:
            try:
                payload = await websocket.receive_json()
            except (WebSocketDisconnect, RuntimeError):
                return
            except (json.JSONDecodeError, ValueError, KeyError):
                if not await _send_json_safe(
                    {
                        "type": "error",
                        "detail": "Invalid WebSocket JSON message.",
                    }
                ):
                    return
                continue
            if not isinstance(payload, dict):
                if not await _send_json_safe(
                    {
                        "type": "error",
                        "detail": "WebSocket message payload must be a JSON object.",
                    }
                ):
                    return
                continue
            msg_type = payload.get("type", "ping")
            if msg_type == "ping":
                if not await _send_json_safe(
                    {
                        "type": "pong",
                        "client_ts": payload.get("client_ts"),
                        "server_ts": time.time() * 1000.0,
                    }
                ):
                    return
            elif msg_type == "simulate":
                latest_sim_payload = payload
                sim_event.set()
            else:
                await _send_json_safe(
                    {
                        "type": "ack",
                        "echo_type": msg_type,
                        "server_ts": time.time() * 1000.0,
                    }
                )
    except WebSocketDisconnect:
        return
    finally:
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass
