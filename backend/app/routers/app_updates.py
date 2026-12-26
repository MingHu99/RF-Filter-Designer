"""GitHub Releases online app update check, installer download, and launcher routes."""

from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException, Query
from pydantic import Field

from app.schemas import ApiEnvelope, Diagnostics, StrictBaseModel
from app.services.app_updater import (
    check_github_release_update,
    get_release_download_status,
    launch_downloaded_installer,
    start_release_asset_download,
)

router = APIRouter()


class AppUpdateDownloadRequest(StrictBaseModel):
    asset_url: str = Field(min_length=12, max_length=2048)
    asset_name: str = Field(min_length=3, max_length=256)
    expected_sha256: str | None = Field(default=None, max_length=128)
    expected_size_bytes: int | None = Field(default=None, ge=0, le=512 * 1024 * 1024)


class AppUpdateInstallRequest(StrictBaseModel):
    download_id: str = Field(min_length=4, max_length=64)
    reveal_only: bool = False


@router.get("/api/v1/app/update/check", response_model=ApiEnvelope[dict])
def api_app_update_check(
    force: bool = Query(default=False),
    include_prerelease: bool = Query(default=False),
) -> ApiEnvelope[dict]:
    """Check GitHub Releases for a newer version of RF Filter Designer."""
    t0 = time.perf_counter()
    try:
        data = check_github_release_update(
            force=force,
            include_prerelease=include_prerelease,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=data,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/app/update/download", response_model=ApiEnvelope[dict])
def api_app_update_download(req: AppUpdateDownloadRequest) -> ApiEnvelope[dict]:
    """Start downloading an allowlisted GitHub Release installer into `<exports_dir>/updates/`."""
    t0 = time.perf_counter()
    try:
        data = start_release_asset_download(
            asset_url=req.asset_url,
            asset_name=req.asset_name,
            expected_sha256=req.expected_sha256,
            expected_size_bytes=req.expected_size_bytes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=data,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.get("/api/v1/app/update/download/{download_id}", response_model=ApiEnvelope[dict])
def api_app_update_download_status(download_id: str) -> ApiEnvelope[dict]:
    """Poll streaming download progress for a GitHub Release installer."""
    t0 = time.perf_counter()
    try:
        data = get_release_download_status(download_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=data,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/app/update/install", response_model=ApiEnvelope[dict])
def api_app_update_install(req: AppUpdateInstallRequest) -> ApiEnvelope[dict]:
    """Launch a verified downloaded installer or reveal it in the file manager."""
    t0 = time.perf_counter()
    try:
        data = launch_downloaded_installer(req.download_id, reveal_only=req.reveal_only)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"启动安装向导失败：{exc}") from exc
    return ApiEnvelope(
        ok=True,
        data=data,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )
