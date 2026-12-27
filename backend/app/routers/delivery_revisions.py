"""Decoupled FastAPI Router for Wave A Delivery Pack, Revision Diff/Rollback & 3-Port Diplexer S3P:
  * POST /api/v1/projects/release-pack
  * GET  /api/v1/projects/{project_id}/revisions/diff
  * GET  /api/v1/projects/{project_id}/revisions/{rev_tag}
  * POST /api/v1/projects/{project_id}/revisions/{rev_tag}/rollback
  * POST /api/v1/export/diplexer-s3p
"""

from __future__ import annotations

import base64
import re
import time
from typing import Any, Literal
from urllib.parse import quote

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import Field

from app.core.diplexer import DiplexerChannelSpec, synthesize_diplexer
from app.schemas import ApiEnvelope, Diagnostics, FiniteFloat, Geometry3DRequest, StrictBaseModel, TouchstoneExportData
from app.services.design_report import build_design_review_report
from app.services.project_workspace import (
    compare_project_revisions,
    diff_project_revisions,
    load_project_revision,
    rollback_project_revision,
    snapshot_project_revision,
)
from app.services.release_pack import build_release_pack_zip, export_planar_lpf_touchstone
from app.services.touchstone import export_touchstone_s3p_string

router = APIRouter(tags=["delivery-revisions"])


class ReleasePackRequest(StrictBaseModel):
    project_name: str = Field(default="rf_filter_release", min_length=1, max_length=120)
    filter_kind: str = "coaxial_cavity"
    spec: dict[str, Any] = Field(default_factory=dict)
    matrix: list[list[FiniteFloat]] | None = None
    geometry_payload: dict[str, Any] | None = None
    s2p_text: str | None = None
    freq_mhz: list[FiniteFloat] | None = None
    s11_db: list[FiniteFloat] | None = None
    s21_db: list[FiniteFloat] | None = None
    extra_checks: list[dict[str, Any]] | None = None
    reliability_summary: dict[str, Any] | None = None
    bench_summary: dict[str, Any] | None = None
    response_mode: Literal["zip", "json"] = "zip"


class CreateRevisionRequest(StrictBaseModel):
    revision_tag: str = Field(..., min_length=1, max_length=80)
    note: str = Field(default="", max_length=240)


class DiplexerS3pExportRequest(StrictBaseModel):
    ch1_order: int = Field(default=4, ge=2, le=16)
    ch1_center_freq_mhz: FiniteFloat = Field(default=1950.0, ge=1.0, le=3e5)
    ch1_bandwidth_mhz: FiniteFloat = Field(default=60.0, ge=0.1, le=1e5)
    ch1_return_loss_db: FiniteFloat = Field(default=20.0, gt=6.0, le=40.0)
    ch2_order: int = Field(default=4, ge=2, le=16)
    ch2_center_freq_mhz: FiniteFloat = Field(default=2140.0, ge=1.0, le=3e5)
    ch2_bandwidth_mhz: FiniteFloat = Field(default=60.0, ge=0.1, le=1e5)
    ch2_return_loss_db: FiniteFloat = Field(default=20.0, gt=6.0, le=40.0)
    optimize_junction: bool = True
    fmt: Literal["ri", "ma", "db"] = "ri"


class DesignReviewReportRequest(StrictBaseModel):
    project_name: str = Field(default="rf_filter_design", min_length=1, max_length=120)
    filter_kind: str = "coaxial_cavity"
    spec: dict[str, Any] = Field(default_factory=dict)
    matrix: list[list[FiniteFloat]] | None = None
    freq_mhz: list[FiniteFloat] | None = None
    s11_db: list[FiniteFloat] | None = None
    s21_db: list[FiniteFloat] | None = None
    group_delay_ns: list[FiniteFloat] | None = None
    readiness_checks: list[dict[str, Any]] | None = None
    geometry_summary: dict[str, Any] | None = None
    geometry_payload: dict[str, Any] | None = None
    reliability_summary: dict[str, Any] | None = None
    bench_summary: dict[str, Any] | None = None


@router.post("/api/v1/report/design-review", response_model=ApiEnvelope[dict])
def api_build_design_review_report(req: DesignReviewReportRequest) -> ApiEnvelope[dict]:
    """Generate a standalone, offline-printable HTML Engineering Design Review Report."""
    t0 = time.perf_counter()
    try:
        pcb_svg: str | None = None
        if req.geometry_payload and (
            req.filter_kind == "siw_cavity"
            or req.filter_kind.startswith("microstrip_")
            or (
                req.filter_kind == "bandstop_notch"
                and str(
                    req.geometry_payload.get("implementation_style")
                    or req.geometry_payload.get("style")
                    or ""
                )
                == "microstrip_stub"
            )
        ):
            try:
                from app.services.release_pack import _resolve_release_geometry_payload
                from bridge_em.model_factory import build_model_from_payload
                from bridge_em.pcb_svg_drawing import export_planar_siw_svg_string

                pl = _resolve_release_geometry_payload(
                    filter_kind=req.filter_kind,
                    spec=req.spec,
                    matrix=req.matrix,
                    geometry_payload=req.geometry_payload,
                )
                mdl = build_model_from_payload(pl)
                pcb_svg = export_planar_siw_svg_string(mdl, dark_mode=False)
            except Exception:
                pcb_svg = None
        report = build_design_review_report(
            project_name=req.project_name,
            filter_kind=req.filter_kind,
            spec=req.spec,
            matrix=req.matrix,
            freq_mhz=req.freq_mhz,
            s11_db=req.s11_db,
            s21_db=req.s21_db,
            group_delay_ns=req.group_delay_ns,
            readiness_checks=req.readiness_checks,
            geometry_summary=req.geometry_summary,
            pcb_blueprint_svg=pcb_svg,
            geometry_payload=req.geometry_payload,
            reliability_summary=req.reliability_summary,
            bench_summary=req.bench_summary,
        )
    except (ValueError, TypeError, KeyError, IndexError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=report,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/export/planar-lpf-s2p", response_model=ApiEnvelope[TouchstoneExportData])
def api_export_planar_lpf(req: Geometry3DRequest, name: str = "filter") -> ApiEnvelope[TouchstoneExportData]:
    """Export the same distributed low-pass response as the release archive."""
    t0 = time.perf_counter()
    try:
        filename, content = export_planar_lpf_touchstone(name, req.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=TouchstoneExportData(filename=filename, content=content),
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/projects/release-pack")
def api_build_release_pack(req: ReleasePackRequest) -> Any:
    """Build a unified Release Pack (.zip) containing HTML report, STEP/DXF, Gerber/BOM, and Touchstone."""
    t0 = time.perf_counter()
    try:
        zip_bytes, manifest = build_release_pack_zip(
            project_name=req.project_name,
            filter_kind=req.filter_kind,
            spec=req.spec,
            matrix=req.matrix,
            geometry_payload=req.geometry_payload,
            s2p_text=req.s2p_text,
            freq_mhz=req.freq_mhz,
            s11_db=req.s11_db,
            s21_db=req.s21_db,
            extra_checks=req.extra_checks,
            reliability_summary=req.reliability_summary,
            bench_summary=req.bench_summary,
        )
    except (ValueError, TypeError, KeyError, IndexError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    ascii_name = re.sub(r"[^A-Za-z0-9_-]+", "_", (req.project_name or "").strip()).strip("_-")[:64] or "release_pack"
    utf8_clean = re.sub(r'[\\/:*?"<>|\r\n]+', "_", (req.project_name or "").strip()).strip("_")[:64] or ascii_name
    ascii_filename = f"{ascii_name}_release_pack.zip"
    utf8_filename = f"{utf8_clean}_release_pack.zip"
    if req.response_mode == "json":
        return ApiEnvelope(
            ok=True,
            data={
                "filename": ascii_filename,
                "size_bytes": len(zip_bytes),
                "manifest": manifest,
                "zip_base64": base64.b64encode(zip_bytes).decode("ascii"),
            },
            diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
        )
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={
            "Content-Disposition": f"attachment; filename=\"{ascii_filename}\"; filename*=UTF-8''{quote(utf8_filename)}",
            "X-Release-File-Count": str(manifest["file_count"]),
        },
    )


@router.post("/api/v1/projects/{project_id}/revisions", response_model=ApiEnvelope[dict])
def api_create_project_revision(project_id: str, req: CreateRevisionRequest) -> ApiEnvelope[dict]:
    """Create a new immutable revision snapshot under projects/<project_id>/revisions/."""
    t0 = time.perf_counter()
    try:
        meta = snapshot_project_revision(project_id, req.revision_tag, note=req.note)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Filesystem rollback error: {exc}") from exc
    return ApiEnvelope(
        ok=True,
        data=meta,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.get("/api/v1/projects/{project_id}/revisions/diff", response_model=ApiEnvelope[dict])
def api_diff_project_revisions(
    project_id: str,
    rev_a: str = Query(..., min_length=1),
    rev_b: str = Query(..., min_length=1),
) -> ApiEnvelope[dict]:
    """Compare two immutable project revisions across S-curves, KPIs, and geometry variables."""
    t0 = time.perf_counter()
    try:
        data = diff_project_revisions(project_id, rev_a, rev_b)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Filesystem rollback error: {exc}") from exc
    return ApiEnvelope(
        ok=True,
        data=data,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.get("/api/v1/projects/{project_id}/revisions/compare", response_model=ApiEnvelope[dict])
def api_compare_project_revisions(
    project_id: str,
    revs: str = Query(..., min_length=1, description="Comma-separated list of 2 to 4 revision tags"),
) -> ApiEnvelope[dict]:
    """Compare 2 to 4 immutable project revisions side-by-side across RF, 3D volume, DFM, yield, and EM KPIs."""
    t0 = time.perf_counter()
    tags = [t.strip() for t in revs.split(",") if t.strip()]
    try:
        data = compare_project_revisions(project_id, tags)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Filesystem compare error: {exc}") from exc
    return ApiEnvelope(
        ok=True,
        data=data,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.get("/api/v1/projects/{project_id}/revisions/{rev_tag}", response_model=ApiEnvelope[dict])
def api_get_project_revision(project_id: str, rev_tag: str) -> ApiEnvelope[dict]:
    """Load detailed metrics, S-curves, and geometry summary for one immutable project revision."""
    t0 = time.perf_counter()
    try:
        data = load_project_revision(project_id, rev_tag)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Filesystem rollback error: {exc}") from exc
    return ApiEnvelope(
        ok=True,
        data=data,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/projects/{project_id}/revisions/{rev_tag}/rollback", response_model=ApiEnvelope[dict])
def api_rollback_project_revision(project_id: str, rev_tag: str) -> ApiEnvelope[dict]:
    """Safely back up current workspace state and restore an immutable revision snapshot."""
    t0 = time.perf_counter()
    try:
        data = rollback_project_revision(project_id, rev_tag, auto_backup=True)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Filesystem rollback error: {exc}") from exc
    return ApiEnvelope(
        ok=True,
        data=data,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/export/diplexer-s3p", response_model=ApiEnvelope[dict])
def api_export_diplexer_s3p(req: DiplexerS3pExportRequest) -> ApiEnvelope[dict]:
    """Synthesize a 3-port star-junction diplexer and export standard reciprocal Touchstone .s3p text."""
    t0 = time.perf_counter()
    try:
        if req.ch1_center_freq_mhz == req.ch2_center_freq_mhz:
            raise ValueError("Channel 1 and Channel 2 center frequencies must be distinct.")
        ch1 = DiplexerChannelSpec(
            order=req.ch1_order,
            center_freq_mhz=req.ch1_center_freq_mhz,
            bandwidth_mhz=req.ch1_bandwidth_mhz,
            return_loss_db=req.ch1_return_loss_db,
        )
        ch2 = DiplexerChannelSpec(
            order=req.ch2_order,
            center_freq_mhz=req.ch2_center_freq_mhz,
            bandwidth_mhz=req.ch2_bandwidth_mhz,
            return_loss_db=req.ch2_return_loss_db,
        )
        res = synthesize_diplexer(ch1, ch2, optimize_junction=req.optimize_junction)
        resp = res.response
        s3p_txt = export_touchstone_s3p_string(
            resp.freq_mhz,
            resp.s11,
            resp.s21,
            resp.s31,
            resp.s22,
            resp.s33,
            resp.s32,
            name=f"diplexer_{int(round(req.ch1_center_freq_mhz))}_{int(round(req.ch2_center_freq_mhz))}MHz",
            fmt=req.fmt,
        )
    except (ValueError, TypeError, KeyError, IndexError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data={
            "filename": f"diplexer_{int(round(req.ch1_center_freq_mhz))}_{int(round(req.ch2_center_freq_mhz))}MHz.s3p",
            "content": s3p_txt,
            "ch1_passband_rl_db": round(float(resp.ch1_passband_rl_db), 3),
            "ch2_passband_rl_db": round(float(resp.ch2_passband_rl_db), 3),
            "min_isolation_db": round(float(resp.min_isolation_db), 2),
            "max_unitarity_error": float(resp.max_unitarity_error),
        },
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )
